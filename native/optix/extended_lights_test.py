"""GPU tests for point, spot and rectangular lights; no application UI is started.
Run: python native/optix/extended_lights_test.py [--build-artifacts]
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-artifacts', action='store_true')
    args = parser.parse_args()
    if args.build_artifacts:
        extension = ROOT/'native/optix/build/Release/_optix.cp310-win_amd64.pyd'
        spec = importlib.util.spec_from_file_location('glw._optix', extension)
        native = importlib.util.module_from_spec(spec)
        sys.modules['glw._optix'] = native
        spec.loader.exec_module(native)
        ptx = ROOT/'native/optix/build/pathtracer.ptx'
    else:
        from glw import _optix as native
        ptx = ROOT/'glw/optix/pathtracer.ptx'
    from native.optix.smoke_test import camera, quad, save
    from PySide6.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    app = QGuiApplication.instance() or QGuiApplication([])
    fmt = QSurfaceFormat(); fmt.setVersion(3, 3); fmt.setProfile(QSurfaceFormat.CoreProfile)
    surface = QOffscreenSurface(); surface.setFormat(fmt); surface.create()
    context = QOpenGLContext(); context.setFormat(fmt)
    assert context.create() and context.makeCurrent(surface)
    output = ROOT/'cache/rt_extended_lights_validation'
    output.mkdir(parents=True, exist_ok=True)
    capabilities = native.probe(); assert capabilities['available'], capabilities
    renderer = native.Renderer(str(ptx))
    executor = ThreadPoolExecutor(max_workers=1)
    view = camera(64, 64, orthographic=True)
    receiver = quad('receiver', extent=1.5, color=(.65,.65,.65,1), roughness=.8)
    statistics = {}
    def point(z=2, **kw):
        return dict(type='point',position=[0,0,z],color=[1,1,1],intensity=3,radius=0) | kw
    def area(**kw):
        return dict(type='area',position=[0,0,2],direction=[0,0,-1],axis_u=[1,0,0],axis_v=[0,1,0],
                    color=[1,1,1],intensity=3,width=1,height=.4,two_sided=False) | kw
    def render(name, lights, meshes=None, spp=128, bounces=1):
        executor.submit(renderer.sync_scene, [receiver] if meshes is None else meshes, {}).result()
        settings=dict(max_bounces=bounces,environment_color=[0,0,0],lights=lights)
        start=time.perf_counter()
        for sample in range(spp):
            status=executor.submit(renderer.render,view,settings,sample==0).result()
            assert not status['cancelled'], name
        pixels=renderer.readback(False)
        assert np.isfinite(pixels).all() and pixels[...,:3].min()>=0,name
        statistics[name]={'mean_rgb':pixels[...,:3].mean(axis=(0,1)).tolist(),
                          'center':float(pixels[28:36,28:36,0].mean()),'seconds':time.perf_counter()-start,'spp':spp}
        save(output/(name+'.png'),pixels)
        return pixels
    try:
        near=render('point_near',[point()],spp=8)
        far=render('point_far',[point(4)],spp=8)
        ratio=float(near[30:34,30:34,0].mean()/far[30:34,30:34,0].mean())
        assert 3.95<ratio<4.05,ratio
        statistics['point_inverse_square_ratio']=ratio
        spot=point() | dict(type='spot',direction=[0,0,-1],inner_angle=10,outer_angle=30)
        spot_image=render('spot_cone',[spot],spp=64)
        point_image=render('spot_point_reference',[point()],spp=64)
        assert np.array_equal(spot_image[28:36,28:36],point_image[28:36,28:36])
        assert not np.any(spot_image[:4,:4,:3])
        x=(56.5/64*2-1); y=(32.5/64*2-1)
        cosine=2/np.sqrt(x*x+y*y+4)
        t=np.clip((cosine-np.cos(np.radians(30)))/(np.cos(np.radians(10))-np.cos(np.radians(30))),0,1)
        expected=float(t*t*(3-2*t)); actual=float(spot_image[32,56,0]/point_image[32,56,0])
        assert abs(actual-expected)<.02,(actual,expected)
        statistics['spot_falloff']={'measured':actual,'expected':expected}
        assert not np.any(render('spot_away',[spot | dict(direction=[0,0,1])],spp=4)[...,:3])
        hard=render('spot_hard_edge',[spot | dict(inner_angle=15,outer_angle=15)],spp=16)
        assert hard[30:34,30:34,0].min()>0 and not np.any(hard[:8,:8,:3])

        front=render('area_front',[area()])
        back=render('area_back',[area(direction=[0,0,1])],spp=8)
        two=render('area_two_sided',[area(direction=[0,0,1],two_sided=True)])
        assert front[28:36,28:36,0].mean()>.02 and not np.any(back[...,:3])
        assert np.array_equal(front,two),float(np.max(np.abs(front-two)))
        small=render('area_small',[area(position=[0,0,4],width=.2,height=.2)])
        large=render('area_double_dimensions',[area(position=[0,0,4],width=.4,height=.4)])
        ratio=float(large[24:40,24:40,0].mean()/small[24:40,24:40,0].mean())
        assert 3.90<ratio<4.10,ratio
        statistics['area_size_power_ratio']=ratio
        split=render('area_split',[area(position=[-.25,0,2],width=.5),area(position=[.25,0,2],width=.5)])
        ratio=float(split[20:44,20:44,0].mean()/front[20:44,20:44,0].mean())
        assert .97<ratio<1.03,ratio
        statistics['area_split_energy_ratio']=ratio
        many=render('area_many',[area(intensity=3/32) for _ in range(32)])
        assert np.allclose(front,many,rtol=2e-6,atol=1e-6)
        four_bounces=render('area_four_bounces',[area()],bounces=4)
        assert np.array_equal(front,four_bounces),'Reflected emitters were counted twice'

        polished=quad('polished',extent=1.5,metallic=1,roughness=.005)
        reflection=render('area_mirror',[area(width=1,height=.3)],meshes=[polished],spp=32)
        assert 2.8<float(reflection[29:35,24:40,0].mean())<3.2
        assert reflection[20:24,28:36,0].max()<.01
        turned=render('area_rotated_rectangle',[area(width=1,height=.3,axis_u=[0,1,0],axis_v=[-1,0,0])],meshes=[polished],spp=32)
        assert turned[20:24,30:34,0].mean()>2.5 and turned[30:34,20:24,0].max()<.01

        pane=quad('null_glass',extent=1.5,transmission=1,ior=1,roughness=.8)
        behind=area(position=[0,0,-1],direction=[0,0,1])
        transmitted=render('area_through_glass',[behind],meshes=[pane],spp=16,bounces=4)
        assert 2.99<float(transmitted[29:35,24:40,0].mean())<3.01
        blocked=render('area_through_glass_blocked',[behind],
                       meshes=[pane,quad('blocker',z=-.5,extent=1.5,color=(0,0,0,1),metallic=1)],spp=8,bounces=4)
        assert not np.any(blocked[...,:3])
        assert not np.any(render('area_transmission_backface',[behind | dict(direction=[0,0,-1])],meshes=[pane],spp=8,bounces=4)[...,:3])
        import trimesh
        geometry=trimesh.creation.icosphere(subdivisions=3,radius=.65)
        glass=dict(id='glass_sphere',geometry_revision=1,instance_revision=1,material_revision=1,
                   vertices=np.asarray(geometry.vertices,dtype=np.float32),indices=np.asarray(geometry.faces,dtype=np.int32),
                   normals=np.asarray(geometry.vertex_normals,dtype=np.float32),transform=np.eye(4,dtype=np.float32),
                   material=dict(base_color=[1,1,1,1],metallic=0,roughness=.005,transmission=1,ior=1.5))
        sphere=render('area_refracted_sphere',[behind | dict(position=[0,0,-2])],meshes=[glass],spp=128,bounces=12)
        assert sphere[30:34,30:34,0].mean()>2 and sphere[0,0,3]==0

        failures=[]
        bad=[spot|dict(inner_angle=31),spot|dict(outer_angle=90),spot|dict(outer_angle=0),
             spot|dict(direction=[0,0,0]),spot|dict(inner_angle=True),spot|dict(color=[1,-1,1]),
             area(width=0),area(height=float('nan')),area(axis_v=[1,0,0]),area(axis_u=[0,0,1]),
             area(two_sided=1),area(direction=[float('inf'),0,1]),area(position=[[0,0,2]])]
        for index,light in enumerate(bad):
            try:
                executor.submit(renderer.render,view,dict(max_bounces=1,environment_color=[0,0,0],lights=[light]),True).result()
            except (ValueError,TypeError,RuntimeError):
                failures.append(index)
            else: raise AssertionError(('Invalid light accepted',light))
        statistics['native_invalid_lights_rejected']=len(failures)
        report=dict(capabilities=capabilities,artifacts=str(ptx),checks=statistics)
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
    finally:
        executor.submit(renderer.close).result();executor.shutdown(wait=True)
        context.doneCurrent()

if __name__=='__main__':
    main()

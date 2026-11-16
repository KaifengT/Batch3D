"""Real OptiX tests for emissive mesh materials, sampling and path-hit MIS.
Run: python native/optix/emission_test.py [--build-artifacts]
Uses a hidden real OpenGL context; writes cache/rt_emission_validation.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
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
    output = ROOT/'cache/rt_emission_validation'; output.mkdir(parents=True, exist_ok=True)
    renderer = native.Renderer(str(ptx)); executor = ThreadPoolExecutor(max_workers=1)
    view = camera(64,64,orthographic=True)
    statistics = {}; revision = 0
    def emitter(name='emitter', z=0, width=1, height=.4, downward=False, **material):
        mesh=quad(name,z=z,extent=1,color=(0,0,0,1),metallic=1,roughness=.5,
                  emission_color=[1,1,1],emission_strength=3,double_sided=False)
        mesh['material'].update(material)
        mesh['vertices'][:,0]*=width/2; mesh['vertices'][:,1]*=height/2
        if downward:
            mesh['indices']=mesh['indices'][:,::-1].copy(); mesh['normals']*=-1
        return mesh
    def render(name, meshes, spp=128, bounces=2, lights=None):
        nonlocal revision
        revision+=1; inputs=copy.deepcopy(meshes)
        for item in inputs:
            for key in ('geometry_revision','material_revision','instance_revision'): item[key]=revision
        executor.submit(renderer.sync_scene,inputs,{}).result()
        settings=dict(max_bounces=bounces,environment_color=[0,0,0],lights=lights or [])
        start=time.perf_counter()
        for sample in range(spp):
            status=executor.submit(renderer.render,view,settings,sample==0).result()
            assert not status['cancelled'], name
        image=renderer.readback(False)
        assert np.isfinite(image).all() and image[...,:3].min()>=0,name
        statistics[name]=dict(mean_rgb=image[...,:3].mean(axis=(0,1)).tolist(),
                              center_rgb=image[29:35,29:35,:3].mean(axis=(0,1)).tolist(),
                              center_alpha=float(image[29:35,29:35,3].mean()),spp=spp,seconds=time.perf_counter()-start)
        save(output/(name+'.png'),image)
        (output/'progress.json').write_text(json.dumps(statistics,indent=2),encoding='utf-8')
        print(name, 'max RGB:', float(image[...,:3].max()), flush=True)
        return image
    def region(image): return float(image[24:40,24:40,0].mean())
    try:
        glow=emitter(width=1.5,height=1.5,emission_color=[.25,.5,1],emission_strength=4)
        primary=render('primary_emission',[glow],spp=4,bounces=1)
        assert np.allclose(primary[20:44,20:44,:3],[1,2,4],atol=1e-6)
        assert primary[32,32,3]==1
        denoised=renderer.readback(True)
        assert np.isfinite(denoised).all() and denoised[24:40,24:40,:3].mean()>.5
        statistics['hdr_emission_denoise_with_black_albedo']=True
        dark=copy.deepcopy(glow);dark['material']['emission_strength']=0
        assert not render('zero_emission',[dark],spp=4,bounces=1)[...,:3].any()
        back=emitter(width=1.5,height=1.5,downward=True)
        assert not render('primary_backface',[back],spp=4,bounces=1)[...,:3].any()
        back['material']['double_sided']=True
        assert np.allclose(render('primary_double_sided',[back],spp=4,bounces=1)[20:44,20:44,:3],3)
        mirrored=copy.deepcopy(glow);mirrored['transform'][0,0]=-1
        assert np.array_equal(render('primary_negative_scale',[mirrored],spp=4,bounces=1),primary)

        textured=emitter(width=1.5,height=1.5,emission_strength=4)
        textured['material']['emission_texture']=np.full((2,2,4),[128,64,255,0],np.uint8)
        tex=render('emission_texture_srgb',[textured],spp=4,bounces=1)
        rgb=np.array([128,64,255])/255.; expected=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)*4
        assert np.allclose(tex[20:44,20:44,:3],expected,rtol=1e-5),expected
        textured['material']['emission_texture']=np.array([[[255,0,0,255],[255,0,0,255]],[[0,0,255,255],[0,0,255,255]]],np.uint8)
        rows=render('emission_texture_rows',[textured],spp=4,bounces=1)
        assert rows[20:24,28:36,0].mean()>rows[20:24,28:36,2].mean()*3
        assert rows[40:44,28:36,2].mean()>rows[40:44,28:36,0].mean()*3
        mask=copy.deepcopy(glow);mask['material'].update(alpha_mode='MASK',base_color=[0,0,0,.1],alpha_cutoff=.5)
        masked=render('alpha_mask_emission',[mask],spp=4,bounces=2)
        assert not masked.any()
        blend=copy.deepcopy(glow);blend['material'].update(alpha_mode='BLEND',base_color=[0,0,0,.25])
        blended=render('alpha_blend_emission',[blend],spp=256,bounces=1)
        assert np.allclose(blended[20:44,20:44,:3].mean(axis=(0,1)),[.25,.5,1],rtol=.04)
        assert np.allclose(blended[20:44,20:44,:3],blended[20:44,20:44,3:4]*[1,2,4],atol=1e-6)

        receiver=quad('receiver',extent=1.5,color=(.65,.65,.65,1),roughness=.8)
        source=emitter(z=4,width=1,height=.4,downward=True)
        one=render('diffuse_emission_one_bounce',[receiver,source],spp=1024,bounces=1)
        two=render('diffuse_emission_mis',[receiver,source],spp=1024,bounces=2)
        ratio=region(two)/region(one);assert .97<ratio<1.03,ratio
        statistics['continuation_mis_energy_ratio']=ratio
        analytic=dict(type='area',position=[0,0,4],direction=[0,0,-1],axis_u=[1,0,0],axis_v=[0,1,0],width=1,height=.4,color=[1,1,1],intensity=3,two_sided=False)
        reference=render('analytic_area_reference',[receiver],spp=1024,bounces=1,lights=[analytic])
        ratio=region(one)/region(reference);assert .97<ratio<1.03,ratio
        statistics['mesh_vs_area_energy_ratio']=ratio
        reversed_source=emitter(z=4,width=1,height=.4)
        back_image=render('diffuse_emission_backface',[receiver,reversed_source],spp=16)
        assert back_image[...,:3].max()<1e-7, float(back_image[...,:3].max())
        reversed_source['material']['double_sided']=True
        double=render('diffuse_emission_double_sided',[receiver,reversed_source],spp=1024,bounces=1)
        assert .97<region(double)/region(one)<1.03
        transformed=copy.deepcopy(source);transformed['transform'][0,0]=-2;transformed['transform'][1,1]=.5
        baked=emitter(z=4,width=2,height=.2,downward=True)
        transformed_image=render('emitter_negative_nonuniform_scale',[receiver,transformed],spp=1024,bounces=1)
        baked_image=render('emitter_baked_nonuniform_scale',[receiver,baked],spp=1024,bounces=1)
        ratio=region(transformed_image)/region(baked_image);assert .97<ratio<1.03,ratio
        statistics['transformed_area_energy_ratio']=ratio
        dim=copy.deepcopy(source);dim['material'].update(alpha_mode='BLEND',base_color=[0,0,0,.25])
        dim_image=render('diffuse_emission_blend',[receiver,dim],spp=1024,bounces=2)
        ratio=region(dim_image)/region(two);assert .23<ratio<.27,ratio
        statistics['emitter_alpha_energy_ratio']=ratio
        masked_source=copy.deepcopy(source);masked_source['material'].update(alpha_mode='MASK',base_color_texture=np.zeros((2,2,4),np.uint8))
        assert not render('diffuse_emission_masked',[receiver,masked_source],spp=16)[...,:3].any()
        blocker=quad('blocker',z=3.5,extent=2,color=(0,0,0,1),metallic=1)
        assert not render('diffuse_emission_blocked',[receiver,source,blocker],spp=32,bounces=1)[...,:3].any()

        rough_glass=quad('rough_glass',extent=1.5,transmission=.6,ior=1.5,roughness=.4)
        broad=emitter(z=4,width=4,height=4,downward=True)
        glass_nee=render('glass_reflection_nee',[rough_glass,broad],spp=1024,bounces=1)
        glass_mis=render('glass_reflection_mis',[rough_glass,broad],spp=1024,bounces=2)
        ratio=region(glass_mis)/region(glass_nee);assert .96<ratio<1.04,ratio
        statistics['glass_reflection_mis_energy_ratio']=ratio
        polished=quad('mirror',extent=1.5,metallic=1,roughness=.005)
        reflected=render('mirror_emission',[polished,source],spp=64,bounces=2)
        assert np.allclose(reflected[29:35,24:40,:3],3,atol=.08)
        pane=quad('null_glass',extent=1.5,transmission=1,ior=1,roughness=.8)
        behind=emitter(z=-1,width=1,height=.4)
        transmitted=render('glass_emission',[pane,behind],spp=16,bounces=4)
        assert np.allclose(transmitted[29:35,24:40,:3],3,atol=1e-5)
        blocker=quad('blocker',z=-.5,extent=1.5,color=(0,0,0,1),metallic=1)
        assert not render('glass_emission_blocked',[pane,behind,blocker],spp=16,bounces=4)[...,:3].any()
        import trimesh
        geometry=trimesh.creation.icosphere(subdivisions=3,radius=.65)
        sphere=dict(id='glass_sphere',geometry_revision=1,instance_revision=1,material_revision=1,
                    vertices=np.asarray(geometry.vertices,dtype=np.float32),indices=np.asarray(geometry.faces,dtype=np.int32),
                    normals=np.asarray(geometry.vertex_normals,dtype=np.float32),transform=np.eye(4,dtype=np.float32),
                    material=dict(base_color=[1,1,1,1],metallic=0,roughness=.005,transmission=1,ior=1.5))
        refracted=render('real_glass_emission',[sphere,emitter(z=-2,width=1,height=.4)],spp=128,bounces=12)
        assert refracted[30:34,30:34,0].mean()>2

        state=copy.deepcopy(glow)
        executor.submit(renderer.sync_scene,[state],{}).result()
        state['material']['emission_strength']=0;state['material_revision']=2
        updated=executor.submit(renderer.sync_scene,[state],{}).result()
        assert updated['geometry_builds']==0 and updated['material_uploads']==1,updated
        executor.submit(renderer.render,view,dict(max_bounces=2,environment_color=[0,0,0],lights=[]),True).result()
        assert not renderer.readback(False)[...,:3].any()
        statistics['material_update_without_geometry_build']=True
        bad=[dict(emission_color=[-1,0,0]),dict(emission_color=[1,2,0]),dict(emission_color=[[1,0,0]]),
             dict(emission_color=[float('nan'),0,0]),dict(emission_strength=-1),dict(emission_strength=float('inf')),
             dict(emission_strength=True),dict(double_sided=1),dict(emission_texture=np.zeros((2,2,3),np.uint8))]
        for change in bad:
            invalid=copy.deepcopy(glow);invalid['material'].update(change)
            try: executor.submit(renderer.sync_scene,[invalid],{}).result()
            except (ValueError,TypeError,RuntimeError): pass
            else: raise AssertionError(('Invalid material accepted',change))
        statistics['invalid_materials_rejected']=len(bad)
        report=dict(capabilities=native.probe(),artifacts=str(ptx),checks=statistics)
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
    finally:
        executor.submit(renderer.close).result();executor.shutdown(wait=True);context.doneCurrent()

if __name__=='__main__': main()

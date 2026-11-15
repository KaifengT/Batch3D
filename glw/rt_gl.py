"""OpenGL presentation for the optional OptiX renderer.

All methods are called on the Qt GUI thread with the widget context current.
The native worker never touches OpenGL objects.
"""
from pathlib import Path
import weakref

import numpy as np
from OpenGL.GL import *


class PathTracePresenter:
    def __init__(self):
        self.pbo = 0
        self.texture = 0
        self.size = (0, 0)
        self.program = None
        self.depth_program = None
        self.locations = {}
        self.depth_locations = {}
        self._alpha_buffers = {}

    def initialize(self, widget):
        if self.program is not None:
            return
        folder = Path(__file__).resolve().parent / 'shaders' / '460'
        version = '{}{}0 core'.format(
            int(glGetIntegerv(GL_MAJOR_VERSION)), int(glGetIntegerv(GL_MINOR_VERSION)))
        self.program = widget.buildShader(
            str(folder / 'ssao_blur_vs.glsl'), str(folder / 'pathtrace_present_fs.glsl'),
            manualVersion=version, validate=False)
        self.depth_program = widget.buildShader(
            str(folder / 'pathtrace_depth_vs.glsl'), str(folder / 'pathtrace_depth_fs.glsl'),
            manualVersion=version, validate=False)
        if not self.program or not self.depth_program:
            raise RuntimeError('Cannot compile path tracing presentation shaders')
        self.locations = {name: glGetUniformLocation(self.program, name) for name in
                          ('u_Texture', 'u_Exposure', 'u_Background')}
        self.depth_locations = {name: glGetUniformLocation(self.depth_program, name) for name in
                                ('u_mvpMatrix', 'u_AlbedoTexture', 'u_EnableAlbedoTexture',
                                 'u_AlphaMask', 'u_AlphaCutoff', 'u_BaseAlpha')}

    def allocate(self, controller, width, height):
        if self.size == (width, height) and self.pbo:
            return
        # A registered GL resource must be released by CUDA before GL deletes it.
        controller.unregister_output()
        self._delete_buffers()
        self.pbo = int(glGenBuffers(1))
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo)
        glBufferData(GL_PIXEL_UNPACK_BUFFER, width * height * 16, None, GL_STREAM_DRAW)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        self.texture = int(glGenTextures(1))
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, height, 0, GL_RGBA, GL_FLOAT, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)
        self.size = (width, height)

    def upload(self, controller):
        width, height = self.size
        if not controller.present(self.pbo, width, height):
            return False
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_FLOAT, None)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        glBindTexture(GL_TEXTURE_2D, 0)
        return True

    def draw(self, widget, exposure):
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_BLEND)
        glDepthMask(GL_FALSE)
        glUseProgram(self.program)
        glActiveTexture(GL_TEXTURE24)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glUniform1i(self.locations['u_Texture'], 24)
        glUniform1f(self.locations['u_Exposure'], exposure)
        glUniform4fv(self.locations['u_Background'], 1, widget._bgColor)
        widget.quad.render()
        glDepthMask(GL_TRUE)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)

    def _discard_alpha_buffer(self, key):
        entry = self._alpha_buffers.pop(key, None)
        if entry is None:
            return
        vao, buffer = entry["vao"], entry["buffer"]
        # Deleting a buffer while its owning VAO is current clears that VAO's
        # reference as well. A later reused VAO id must not be modified.
        if glIsVertexArray(vao):
            glBindVertexArray(vao)
            binding = int(np.asarray(glGetVertexAttribiv(
                4, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING)).flat[0])
            if binding == buffer:
                glDisableVertexAttribArray(4)
                glDeleteBuffers(1, [buffer])
                glBindVertexArray(0)
                return
            glBindVertexArray(0)
        glDeleteBuffers(1, [buffer])

    def _bind_source_alpha(self, obj):
        source = getattr(obj, 'rt_source_color', obj.color)
        source_array = np.asarray(source)
        vao = int(obj.vao.getVAO())
        signature = (vao, tuple(getattr(obj, 'rt_revision', (0, 0, 0)))[0],
                     id(source), source_array.shape, source_array.dtype.str,
                     len(obj.vertex))
        key = id(obj)
        entry = self._alpha_buffers.get(key)
        if (entry is not None and entry["object"]() is obj
                and entry["signature"] == signature):
            return
        self._discard_alpha_buffer(key)
        values = np.asarray(source, dtype=np.float32).reshape(-1, source_array.shape[-1])
        alpha = np.ones(len(obj.vertex), dtype=np.float32)
        if values.shape[1] == 4:
            alpha[:] = values[:, 3]
            if np.issubdtype(source_array.dtype, np.integer) or np.max(values, initial=0) > 1:
                alpha /= 255.0
        alpha = np.ascontiguousarray(alpha)
        buffer = int(glGenBuffers(1))
        self._alpha_buffers[key] = {"vao": vao, "buffer": buffer,
                                    "signature": signature, "object": weakref.ref(obj)}
        try:
            glBindVertexArray(vao)
            glBindBuffer(GL_ARRAY_BUFFER, buffer)
            glBufferData(GL_ARRAY_BUFFER, alpha.nbytes, alpha, GL_STATIC_DRAW)
            glEnableVertexAttribArray(4)
            glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, 4, None)
        except Exception:
            self._discard_alpha_buffer(key)
            raise
        finally:
            glBindVertexArray(0)
            glBindBuffer(GL_ARRAY_BUFFER, 0)

    def draw_occluders(self, widget, occluders, view, projection):
        """Only opaque/masked meshes occlude the scientific annotation layer."""
        occluders = list(occluders)
        active = {id(obj) for obj, _ in occluders}
        for key in list(self._alpha_buffers):
            if key not in active:
                self._discard_alpha_buffer(key)
        glUseProgram(self.depth_program)
        glDisable(GL_BLEND)
        glDisable(GL_CULL_FACE)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(GL_TRUE)
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE)
        try:
            for obj, material in occluders:
                self._bind_source_alpha(obj)
                mvp = projection @ view @ obj.transform
                glUniformMatrix4fv(self.depth_locations['u_mvpMatrix'], 1, GL_FALSE, mvp.T, None)
                glUniform1i(self.depth_locations['u_AlphaMask'], material.get('alpha_mode') == 'MASK')
                glUniform1f(self.depth_locations['u_AlphaCutoff'], material.get('alpha_cutoff', 0.5))
                alpha = float(material.get('base_color', [1, 1, 1, 1])[3])
                glUniform1f(self.depth_locations['u_BaseAlpha'], alpha)
                obj.render(locMap=self.depth_locations)
        finally:
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def _delete_buffers(self):
        if self.pbo:
            glDeleteBuffers(1, [self.pbo])
        if self.texture:
            glDeleteTextures(1, [self.texture])
        self.pbo = self.texture = 0
        self.size = (0, 0)

    def close(self):
        for key in list(self._alpha_buffers):
            self._discard_alpha_buffer(key)
        self._delete_buffers()
        if self.program:
            glDeleteProgram(self.program)
        if self.depth_program:
            glDeleteProgram(self.depth_program)
        self.program = self.depth_program = None

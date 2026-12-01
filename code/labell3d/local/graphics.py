"""Offscreen context selection outside the reviewed scientific renderer."""
import os
import sys


def backend_name(platform=None,environment=None):
    environment=os.environ if environment is None else environment
    platform=sys.platform if platform is None else platform
    explicit=environment.get('LABELL3D_GL_BACKEND','').strip()
    if explicit:
        return None if explicit=='default' else explicit
    return 'egl' if platform.startswith('linux') and not environment.get('DISPLAY') else None


def configure():
    backend=backend_name()
    if backend is None:return None
    import moderngl
    current=moderngl.create_standalone_context
    if getattr(current,'_labell3d_backend',None)==backend:return backend
    original=getattr(current,'_labell3d_original',current)
    def create_context(**settings):
        settings.setdefault('backend',backend)
        return original(**settings)
    create_context._labell3d_backend=backend
    create_context._labell3d_original=original
    moderngl.create_standalone_context=create_context
    return backend

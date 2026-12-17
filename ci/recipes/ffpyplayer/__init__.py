from pythonforandroid.recipe import PyProjectRecipe, Recipe
from pythonforandroid.util import ensure_dir
from pythonforandroid.logger import info_main
from os.path import join, exists

# FFmpeg 8 removed libavcodec/avfft.h. ffpyplayer 4.5.x still emits
# `#include "libavcodec/avfft.h"` in its Cython-generated pic.c (from the
# `extern from` block in ffpyplayer/includes/ffmpeg.pxi), but those RDFT
# declarations are never actually used (kivy/python-for-android#3409,
# matham/ffpyplayer#204). Declarations-only shim is enough to compile.
AVFFT_COMPAT_HEADER = """\
/* Compatibility shim for FFmpeg >= 8.0 (avfft.h was removed). */
#ifndef FFPYPLAYER_LIBAVCODEC_AVFFT_H
#define FFPYPLAYER_LIBAVCODEC_AVFFT_H

typedef enum RDFTransformType {
    DFT_R2C,
    IDFT_C2R,
    IDFT_R2C,
    DFT_C2R,
} RDFTransformType;

typedef struct RDFTContext RDFTContext;

void av_rdft_end(RDFTContext *);
RDFTContext *av_rdft_init(int, RDFTransformType);
void av_rdft_calc(RDFTContext *, float *);

#endif
"""


class FFPyPlayerRecipe(PyProjectRecipe):
    version = 'v4.5.1'
    url = 'https://github.com/matham/ffpyplayer/archive/{version}.zip'
    depends = ['python3', 'sdl2', 'ffmpeg']
    patches = ["setup.py.patch"]
    opt_depends = ['openssl', 'ffpyplayer_codecs']

    def get_recipe_env(self, arch, with_flags_in_cc=True):
        env = super().get_recipe_env(arch)

        build_dir = Recipe.get_recipe('ffmpeg', self.ctx).get_build_dir(arch.arch)
        env["FFMPEG_INCLUDE_DIR"] = join(build_dir, "include")
        env["FFMPEG_LIB_DIR"] = join(build_dir, "lib")

        env["SDL_INCLUDE_DIR"] = join(self.ctx.bootstrap.build_dir, 'jni', 'SDL', 'include')
        env["SDL_LIB_DIR"] = join(self.ctx.bootstrap.build_dir, 'libs', arch.arch)

        env["USE_SDL2_MIXER"] = '1'

        # ffpyplayer does not allow to pass more than one include dir for sdl2_mixer (and ATM is
        # not needed), so we only pass the first one.
        sdl2_mixer_recipe = self.get_recipe('sdl2_mixer', self.ctx)
        env["SDL2_MIXER_INCLUDE_DIR"] = sdl2_mixer_recipe.get_include_dirs(arch)[0]

        # NDKPLATFORM and LIBLINK are our switches for detecting Android platform, so can't be empty
        # FIXME: We may want to introduce a cleaner approach to this?
        env['NDKPLATFORM'] = "NOTNONE"
        env['LIBLINK'] = 'NOTNONE'

        # ffmpeg recipe enables GPL components only if ffpyplayer_codecs recipe used.
        # Therefore we need to disable libpostproc if skipped.
        if 'ffpyplayer_codecs' not in self.ctx.recipe_build_order:
            env["CONFIG_POSTPROC"] = '0'

        # Place the declarations-only compatibility header into the FFmpeg
        # include dir that FFMPEG_INCLUDE_DIR points at, before the Cython /
        # setup.py build compiles pic.c.
        compat_dir = join(build_dir, "include", "libavcodec")
        compat = join(compat_dir, "avfft.h")
        if not exists(compat):
            ensure_dir(compat_dir)
            with open(compat, "w", encoding="utf-8") as fh:
                fh.write(AVFFT_COMPAT_HEADER)
            info_main("ffpyplayer: installed libavcodec/avfft.h compatibility header")

        return env


recipe = FFPyPlayerRecipe()

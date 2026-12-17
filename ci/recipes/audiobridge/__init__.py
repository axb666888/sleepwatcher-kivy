"""Local p4a recipe that bundles the AudioBridge Java helper into the APK dex.

p4a copies recipes' java sources into ``ctx.javaclass_dir`` and gradle compiles
them into classes*.dex.  The pyjnius recipe does exactly this, so we mirror it.
"""

from os.path import join

import sh
from pythonforandroid.recipe import IncludedFilesBehaviour, Recipe
from pythonforandroid.toolchain import info, shprint


class AudioBridgeRecipe(IncludedFilesBehaviour, Recipe):
    name = "audiobridge"
    version = None
    url = None
    src_filename = "java"
    depends = ["pyjnius"]

    def build_arch(self, arch):
        info("Copying AudioBridge java class to classes build dir")
        shprint(
            sh.cp,
            "-a",
            join(self.get_build_dir(arch.arch), "org"),
            self.ctx.javaclass_dir,
        )


recipe = AudioBridgeRecipe()

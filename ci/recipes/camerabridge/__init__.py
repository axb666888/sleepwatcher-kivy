"""Local p4a recipe that bundles the CameraBridge Java helper into the APK dex.

Mirrors ``audiobridge``: p4a copies recipes' java sources into
``ctx.javaclass_dir`` and gradle compiles them into classes*.dex.
"""

from os.path import join

import sh
from pythonforandroid.recipe import IncludedFilesBehaviour, Recipe
from pythonforandroid.toolchain import info, shprint


class CameraBridgeRecipe(IncludedFilesBehaviour, Recipe):
    name = "camerabridge"
    version = None
    url = None
    src_filename = "java"
    depends = ["pyjnius"]

    def build_arch(self, arch):
        info("Copying CameraBridge java class to classes build dir")
        shprint(
            sh.cp,
            "-a",
            join(self.get_build_dir(arch.arch), "org"),
            self.ctx.javaclass_dir,
        )


recipe = CameraBridgeRecipe()

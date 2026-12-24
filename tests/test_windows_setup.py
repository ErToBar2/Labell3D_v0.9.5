"""Exercise the real Windows launchers with an isolated, offline WinGet stand-in."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv


@unittest.skipUnless(os.name == "nt" and sys.version_info[:2] == (3, 12), "Windows Python 3.12")
class WindowsSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="BR-05 test ")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.app = self.work / "Standalone/Standalone/Labell3D-0.9.5"
        self.app.mkdir(parents=True)
        src = Path(__file__).resolve().parents[1]
        for name in ("Python312.cmd", "Start Labell3d.bat"):
            shutil.copyfile(src / name, self.app / name)
        for name in ("Submit3D.cmd", "Submit3D.py"):
            shutil.copyfile(src / name, self.work / name)
        marker = self.app / "code/labell3d/prediction_viewer/benchmark_selection.py"
        marker.parent.mkdir(parents=True)
        marker.touch()
        self.bin = self.work / "tools/Scripts"
        venv.create(self.bin.parent, with_pip=False)
        # Renaming the venv redirector makes "winget install ..." run the local
        # Python script named "install". No system package manager is reachable.
        (self.bin / "python.exe").rename(self.bin / "winget.exe")
        self.install = self.work / "install"
        self.install.write_text(
            "from pathlib import Path\n"
            "import shutil, sys, venv\n"
            "Path('called').write_text(' '.join(sys.argv))\n"
            "target = Path('Programs/Python/Python312')\n"
            "venv.create(target, with_pip=False)\n"
            "shutil.copyfile(target / 'Scripts/python.exe', target / 'python.exe')\n"
        )
        self.env = dict(os.environ, PATH=str(self.bin), LOCALAPPDATA=str(self.work),
                        ProgramFiles=str(self.work), LABELL3D_PYTHON="", LABELL3D_NO_PAUSE="1")
        self.log = self.work / "called"

    def launch(self, reply, command="Submit3D.cmd --help"):
        return subprocess.run([os.environ["ComSpec"], "/d", "/c", command],
                              cwd=self.work, input=reply, capture_output=True,
                              text=True, timeout=20, env=self.env)

    def test_explicit_opt_in_only(self):
        for reply in ("", "\n", "No\n", "maybe\n", "y & echo unexpected > sentinel\n"):
            with self.subTest(reply=reply):
                result = self.launch(reply)
                self.assertEqual(result.returncode, 1)
                self.assertIn("Installation skipped", result.stdout)
                self.assertIn("python.org/downloads", result.stdout)
                self.assertFalse(self.log.exists())
                self.assertFalse((self.work / "sentinel").exists())

    def test_no_winget(self):
        self.env["PATH"] = str(self.work / "missing")
        result = self.launch("yes\n")
        self.assertIn("WinGet) is unavailable", result.stdout)
        self.assertIn("python.org/downloads", result.stdout)
        self.assertEqual(result.returncode, 1)

    def test_install_then_reuse(self):
        result = self.launch("Yes\n")
        self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
        self.assertIn("usage: Submit3D.py", result.stdout)
        command = self.log.read_text()
        self.assertIn("--id Python.Python.3.12 --exact --source winget --scope user --architecture x64", command)
        self.assertIn("PrependPath=0", command)
        self.log.unlink()
        repeated = self.launch("")
        self.assertEqual(repeated.returncode, 0)
        self.assertNotIn("Install 64-bit", repeated.stdout)
        self.assertFalse(self.log.exists())

    def test_install_requires_verified_interpreter(self):
        for code in (0, 5):
            self.install.write_text(f"raise SystemExit({code})\n")
            result = self.launch("y\n")
            self.assertIn(f"exit {code}", result.stdout)
            self.assertIn("python.org/downloads", result.stdout)
            self.assertEqual(result.returncode, 1)

    def test_legacy_python_command_also_offers_install(self):
        result = subprocess.run([sys.executable, "-I", "Submit3D.py"], cwd=self.work,
                                input="n\n", capture_output=True, text=True, timeout=20, env=self.env)
        self.assertIn("Install 64-bit", result.stdout)
        self.assertIn("Installation skipped", result.stdout)
        self.assertFalse(self.log.exists())
        self.assertFalse((self.app / ".venv").exists())
        self.assertEqual(result.returncode, 1)

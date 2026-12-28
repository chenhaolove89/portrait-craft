"""Run with python -m unittest discover -s scripts -p test_package_windows_store.py."""

import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree as ET
import zipfile

import package_windows_store as store


class WindowsStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.identity_path = self.root / "identity.json"
        self.fixture = {
            "Name": "Test.OnlyForUnitTests", "Publisher": "CN=Test",
            "DisplayName": "A & B", "PublisherDisplayName": "Tester & Company",
        }

    def read(self, identity):
        self.identity_path.write_text(json.dumps(identity), encoding="utf-8-sig")
        return store.load_identity(self.identity_path)

    def test_release_requires_explicit_identity(self):
        self.assertEqual(store.load_identity(None), store.PREVIEW)
        for invalid in [{}, store.PREVIEW, self.fixture | {"Publisher": "CN=placeholder"},
                        self.fixture | {"Name": "bad name"}, self.fixture | {"DisplayName": ""},
                        self.fixture | {"extra": "unexpected"}]:
            with self.subTest(keys=list(invalid)), self.assertRaises(ValueError):
                self.read(invalid)

    def test_store_version(self):
        for version in ["1.0.0.0", "65535.65535.65535.0"]:
            self.assertEqual(store.validate_version(version), version)
        for version in ["0.4.2.0", "1.0.0.1", "1.0.65536.0", "1.0.1", "1.0.0-beta.2", "1.00.0.0"]:
            with self.subTest(version=version), self.assertRaises(ValueError):
                store.validate_version(version)

    def test_manifest_roundtrip_and_minimum_capabilities(self):
        manifest = self.root / "AppxManifest.xml"
        store.write_manifest(manifest, self.read(self.fixture), "1.0.0.0")
        package = ET.parse(manifest)
        self.assertEqual(package.findtext("{*}Properties/{*}DisplayName"), "A & B")
        self.assertEqual(package.findtext("{*}Properties/{*}PublisherDisplayName"), "Tester & Company")
        self.assertEqual(package.find("{*}Identity").get("ProcessorArchitecture"), "x64")
        self.assertEqual(package.find(".//{*}Application").get("Executable"), r"app\portrait-craft-desktop.exe")
        self.assertEqual(package.find(".//{*}Protocol").get("Name"), "portraitcraft")
        self.assertEqual([cap.get("Name") for cap in package.find("{*}Capabilities")], ["runFullTrust"])

    def test_verify_rejects_unknown_or_changed_files(self):
        source = self.root / "LICENSE.txt"
        source.write_bytes(b"expected")
        msix = self.root / "test.msix"
        with zipfile.ZipFile(msix, "w") as zf:
            zf.writestr("AppxBlockMap.xml", '<BlockMap><File Name="LICENSE.txt"/></BlockMap>')
            zf.writestr("[Content_Types].xml", "<Types/>")
            zf.write(source, source.name)
        manifest = {source.name: source}
        self.assertEqual(store.verify(msix, manifest), {source.name: store.sha256(source)})
        source.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Incorrect packaged content"):
            store.verify(msix, manifest)
        with zipfile.ZipFile(msix, "a") as zf:
            zf.writestr("unwanted.txt", "unexpected")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            store.verify(msix, manifest)


if __name__ == "__main__":
    unittest.main()

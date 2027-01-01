"""Cross-platform manifest tests, plus Windows SDK checks when installed."""

import importlib.util
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/package_windows_store.py"
_spec = importlib.util.spec_from_file_location("package_windows_store", _SCRIPT)
store = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(store)


def test_store_manifest_matches_real_language_resources(tmp_path: Path):
    manifest = tmp_path / "AppxManifest.xml"
    store.write_manifest(manifest, store.PREVIEW, "1.0.0.0")
    store.write_resources(tmp_path)
    package = ET.parse(manifest)
    languages = [res.get("Language") for res in package.findall("{*}Resources/{*}Resource")]
    assert languages == ["en-US", "zh-CN", "ja-JP"]
    assert package.find(".//{*}VisualElements").get("Description") == "ms-resource:AppDescription"
    assert package.findtext("{*}Properties/{*}DisplayName") == store.PREVIEW["DisplayName"]
    for lang in languages:
        strings = ET.parse(tmp_path / "Strings" / lang / "Resources.resw")
        assert strings.findtext('data[@name="AppDescription"]/value') == store.DESCRIPTIONS[lang]


@pytest.mark.skipif(os.name != "nt", reason="MakePri is in the Windows SDK")
def test_store_index_contains_all_translations(tmp_path: Path):
    try:
        sdk = store.sdk_tool().with_name("makepri.exe")
    except (KeyError, FileNotFoundError):
        pytest.skip("Windows SDK unavailable")
    if not sdk.is_file():
        pytest.skip("MakePri unavailable")
    manifest = tmp_path / "AppxManifest.xml"
    store.write_manifest(manifest, store.PREVIEW, "1.0.0.0")
    index = store.build_resource_index(tmp_path, manifest, sdk)
    dump = tmp_path / "dump.xml"
    subprocess.run([sdk, "dump", "/if", index, "/of", dump, "/dt", "detailed"], check=True)
    values = set(ET.parse(dump).getroot().itertext())
    assert set(store.DESCRIPTIONS.values()) <= values

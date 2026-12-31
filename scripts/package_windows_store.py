"""Build an unsigned x64 MSIX with the official Windows SDK. Never install or publish it."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import struct
import subprocess
import tempfile
from xml.etree import ElementTree as ET
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TAURI = ROOT / "apps/desktop/src-tauri"
MODELS = ROOT / "backend/src/portrait_craft/models"
PREVIEW = {
    "Name": "PortraitCraft.LocalPreview",
    "Publisher": "CN=PortraitCraft Local Preview",
    "PublisherDisplayName": "Portrait Craft Local Preview",
    "DisplayName": "Portrait Craft (Local Preview)",
}
LOGOS = {"StoreLogo": 50, "Square44x44Logo": 44, "Square150x150Logo": 150}
NS = "http://schemas.microsoft.com/appx/manifest/foundation/windows10"
UAP = "http://schemas.microsoft.com/appx/manifest/uap/windows10"
RESCAP = "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"


def load_identity(path: Path | None) -> dict[str, str]:
    if path is None:
        return PREVIEW.copy()
    identity = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(identity, dict) or set(identity) != set(PREVIEW):
        raise ValueError("Expected only Name, Publisher, PublisherDisplayName and DisplayName")
    for key, value in identity.items():
        if not isinstance(value, str) or not value.strip() or value.strip() != value:
            raise ValueError(f"Missing or malformed Store identity field: {key}")
        if re.search(r"[<>\x00-\x1f]|placeholder|your[-_ ]?(publisher|name)|local[ ._-]?preview|待填", value, re.I):
            raise ValueError(f"Temporary or placeholder Store identity field: {key}")
    if not re.fullmatch(r"[a-zA-Z0-9.-]{3,50}", identity["Name"]):
        raise ValueError("Invalid Package/Identity/Name")
    if not re.fullmatch(r"CN=.{1,8189}", identity["Publisher"]):
        raise ValueError("Use Package/Identity/Publisher from Partner Center")
    return identity


def validate_version(version: str) -> str:
    if not re.fullmatch(r"[1-9][0-9]{0,4}(\.(0|[1-9][0-9]{0,4})){2}\.0", version):
        raise ValueError("MSIX version must have the form M.m.b.0 with M >= 1")
    if max(map(int, version.split("."))) > 65535:
        raise ValueError("Each version number must be <= 65535")
    return version


def write_manifest(path: Path, identity: dict[str, str], version: str) -> None:
    package = ET.Element("Package", {
        "xmlns": NS, "xmlns:uap": UAP, "xmlns:rescap": RESCAP, "IgnorableNamespaces": "uap rescap",
    })
    ET.SubElement(package, "Identity", Name=identity["Name"], Publisher=identity["Publisher"],
                  Version=validate_version(version), ProcessorArchitecture="x64")
    props = ET.SubElement(package, "Properties")
    for name in ("DisplayName", "PublisherDisplayName"):
        ET.SubElement(props, name).text = identity[name]
    ET.SubElement(props, "Logo").text = r"Assets\StoreLogo.png"
    ET.SubElement(ET.SubElement(package, "Dependencies"), "TargetDeviceFamily",
                  Name="Windows.Desktop", MinVersion="10.0.19041.0", MaxVersionTested="10.0.22631.0")
    ET.SubElement(ET.SubElement(package, "Resources"), "Resource", Language="zh-CN")
    app = ET.SubElement(ET.SubElement(package, "Applications"), "Application",
                        Id="PortraitCraft", Executable=r"app\portrait-craft-desktop.exe",
                        EntryPoint="Windows.FullTrustApplication")
    ET.SubElement(app, "uap:VisualElements", DisplayName=identity["DisplayName"],
                  Description="本地人像精修与批量照片处理", BackgroundColor="transparent",
                  Square150x150Logo=r"Assets\Square150x150Logo.png",
                  Square44x44Logo=r"Assets\Square44x44Logo.png")
    extension = ET.SubElement(ET.SubElement(app, "Extensions"), "uap:Extension",
                              Category="windows.protocol")
    ET.SubElement(extension, "uap:Protocol", Name="portraitcraft")
    ET.SubElement(ET.SubElement(package, "Capabilities"), "rescap:Capability", Name="runFullTrust")
    ET.indent(package)
    ET.ElementTree(package).write(path, encoding="utf-8", xml_declaration=True)


def sdk_tool() -> Path:
    kits = Path(os.environ["ProgramFiles(x86)"]) / "Windows Kits/10/bin"
    matches = [p for p in kits.glob("10.*/x64/makeappx.exe")
               if re.fullmatch(r"10\.\d+\.\d+\.\d+", p.parents[1].name)]
    if matches:
        return max(matches, key=lambda p: tuple(map(int, p.parents[1].name.split("."))))
    raise FileNotFoundError("Install the Windows SDK with x64 MakeAppx.exe or supply --makeappx")


def validate_binary(path: Path) -> None:
    with path.open("rb") as f:
        if f.read(2) != b"MZ":
            raise ValueError(f"Expected a PE binary: {path}")
        f.seek(0x3C)
        f.seek(struct.unpack("<I", f.read(4))[0])
        if f.read(6) != b"PE\x00\x00\x64\x86":
            raise ValueError(f"Expected an x64 executable: {path}")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def payload(work: Path, identity: dict[str, str], version: str) -> dict[str, Path]:
    shell = TAURI / "target/release/portrait-craft-desktop.exe"
    target = "x86_64-pc-windows-msvc.exe"
    archive = TAURI / "resources/cuda-runtime.zip"
    files = {
        "app/portrait-craft-desktop.exe": shell,
        "app/portrait-craft-store-backend.exe": TAURI / f"binaries/portrait-craft-backend-{target}",
        "app/portrait-craft-tsnet.exe": TAURI / f"binaries/portrait-craft-tsnet-{target}",
        "app/cuda-runtime.zip": archive,
        "LICENSE.txt": ROOT / "LICENSE",
        "Notices/Models/Apache-2.0.txt": MODELS / "Apache-2.0.txt",
        "Notices/Models/NOTICE.md": MODELS / "NOTICE.md",
    }
    for name, source in files.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        if name.endswith(".exe"):
            validate_binary(source)
    binary = shell.read_bytes()
    if not all(marker in binary for marker in (
        b"portrait-craft-store-backend.exe", b"dev.portraitcraft.studio.store"
    )):
        raise ValueError("Rebuild with tauri.store.conf.json before packaging")
    with zipfile.ZipFile(archive) as cuda:
        if not cuda.namelist() or cuda.testzip() is not None:
            raise ValueError("CUDA runtime archive is missing or corrupt")
    manifest = work / "AppxManifest.xml"
    write_manifest(manifest, identity, version)
    files[manifest.name] = manifest
    with Image.open(TAURI / "icons/icon.png") as original:
        for name, size in LOGOS.items():
            logo = work / f"{name}.png"
            original.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS).save(logo)
            files[f"Assets/{logo.name}"] = logo
    return files


def verify(msix: Path, files: dict[str, Path]) -> dict[str, str]:
    hashes = {}
    with zipfile.ZipFile(msix) as zf:
        expected = set(files) | {"AppxBlockMap.xml", "[Content_Types].xml"}
        if set(zf.namelist()) != expected or len(zf.namelist()) != len(expected):
            raise ValueError("Unexpected, duplicate or missing entries in the unsigned MSIX")
        entries = ET.fromstring(zf.read("AppxBlockMap.xml")).findall("{*}File")
        if {f.attrib["Name"].replace("\\", "/") for f in entries} != set(files):
            raise ValueError("Payload and block map disagree")
        for name, original in files.items():
            with zf.open(name) as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            if hashes[name] != sha256(original):
                raise ValueError(f"Incorrect packaged content: {name}")
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="Use local-only identity")
    mode.add_argument("--identity-file", type=Path, help="Product identity JSON from Partner Center")
    parser.add_argument("--version", type=validate_version, required=True, help="Numeric Store version M.m.b.0")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--makeappx", type=Path, help="Path to x64 MakeAppx.exe")
    args = parser.parse_args()
    identity = load_identity(args.identity_file)
    tool = args.makeappx or sdk_tool()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    tag = "PREVIEW" if args.preview else "STORE"
    msix = dest / f"PortraitCraft-{tag}-{args.version}-x64.msix"
    report = msix.with_suffix(".json")
    if msix.exists() or report.exists():
        raise FileExistsError(f"Choose a fresh output directory or version: {msix}")
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        work = Path(folder)
        files = payload(work, identity, args.version)
        mapping = work / "mapping.txt"
        lines = ['[Files]'] + [f'"{src}" "{PureWindowsPath(name)}"' for name, src in files.items()]
        mapping.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        candidate = work / msix.name
        subprocess.run([tool, "pack", "/f", mapping, "/p", candidate, "/nc"], check=True)
        hashes = verify(candidate, files)
        summary = {
            "preview": args.preview, "identity": identity, "version": args.version,
            "signed": False, "package": msix.name, "size": candidate.stat().st_size,
            "sha256": sha256(candidate), "files": hashes,
        }
        candidate.rename(msix)
        report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verified unsigned {tag} package: {msix}")
    print("Not for submission." if args.preview else "Check identity and release content before submission.")


if __name__ == "__main__":
    main()

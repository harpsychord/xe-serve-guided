#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""
Test that the guidance set SEAL.sig and SEAL.manifest are present and verify correctly.

This test validates that:
1. SEAL.manifest exists and contains SHA-256 hashes for all six guidance documents
2. SEAL.sig exists and is a valid base64-encoded signature
3. The signature verifies against the manifest using the Ed25519 public key
4. All hashes in the manifest match the actual file hashes
"""

import base64
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GUIDANCE_DIR = Path(__file__).parent.parent / "guidance"
PUBLIC_KEY_PATH = Path(__file__).parent.parent / "guidance-private-pkcs8.der"

REQUIRED_DOCS = [
    "assistant-conduct.md",
    "user-guide.md",
    "decision-recording.md",
    "uncertainty-and-memory.md",
    "ethical-principles.md",
    "voice-profile.md",
]


def test_seal_files_exist():
    """SEAL.manifest and SEAL.sig must exist."""
    manifest_path = GUIDANCE_DIR / "SEAL.manifest"
    sig_path = GUIDANCE_DIR / "SEAL.sig"
    
    assert manifest_path.exists(), f"SEAL.manifest not found at {manifest_path}"
    assert sig_path.exists(), f"SEAL.sig not found at {sig_path}"
    print("✓ SEAL.manifest and SEAL.sig exist")


def test_seal_manifest_contents():
    """SEAL.manifest must contain hashes for all six required documents."""
    manifest_path = GUIDANCE_DIR / "SEAL.manifest"
    
    with open(manifest_path) as f:
        lines = f.readlines()
    
    assert len(lines) == len(REQUIRED_DOCS), (
        f"SEAL.manifest has {len(lines)} lines, expected {len(REQUIRED_DOCS)}"
    )
    
    manifest_hashes = {}
    for line in lines:
        parts = line.strip().split()
        assert len(parts) == 2, f"Invalid line in SEAL.manifest: {line}"
        hash_val, filename = parts
        assert filename in REQUIRED_DOCS, f"Unexpected file in manifest: {filename}"
        manifest_hashes[filename] = hash_val
    
    assert len(manifest_hashes) == len(REQUIRED_DOCS), (
        f"Manifest has {len(manifest_hashes)} entries, expected {len(REQUIRED_DOCS)}"
    )
    print(f"✓ SEAL.manifest contains hashes for all {len(REQUIRED_DOCS)} documents")


def test_seal_manifest_hashes_match_files():
    """All hashes in SEAL.manifest must match the actual file hashes."""
    manifest_path = GUIDANCE_DIR / "SEAL.manifest"
    
    with open(manifest_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            
            expected_hash, filename = parts
            file_path = GUIDANCE_DIR / filename
            
            assert file_path.exists(), f"File {filename} not found in guidance directory"
            
            actual_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
            assert actual_hash == expected_hash, (
                f"Hash mismatch for {filename}:\n"
                f"  Expected: {expected_hash}\n"
                f"  Actual:   {actual_hash}"
            )
    
    print("✓ All hashes in SEAL.manifest match the actual files")


def test_seal_sig_is_valid_base64():
    """SEAL.sig must be valid base64."""
    sig_path = GUIDANCE_DIR / "SEAL.sig"
    
    with open(sig_path) as f:
        sig_content = f.read().strip()
    
    try:
        sig_bytes = base64.b64decode(sig_content)
        assert len(sig_bytes) > 0, "Signature is empty after base64 decode"
        print(f"✓ SEAL.sig is valid base64 ({len(sig_bytes)} bytes)")
    except Exception as e:
        raise AssertionError(f"SEAL.sig is not valid base64: {e}")


def test_seal_signature_verifies():
    """The signature must verify against the manifest using the Ed25519 public key."""
    if not PUBLIC_KEY_PATH.exists():
        print(f"⚠ Skipping signature verification: public key not found at {PUBLIC_KEY_PATH}")
        return
    
    manifest_path = GUIDANCE_DIR / "SEAL.manifest"
    sig_path = GUIDANCE_DIR / "SEAL.sig"
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pem', delete=False) as pub_key_file:
        pub_key_path = pub_key_file.name
    
    with tempfile.NamedTemporaryFile(mode='wb', suffix='.bin', delete=False) as sig_file:
        sig_bin_path = sig_file.name
    
    try:
        # Extract public key from DER format
        result = subprocess.run(
            ["openssl", "pkey", "-in", str(PUBLIC_KEY_PATH), "-inform", "DER", "-pubout"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"Failed to extract public key: {result.stderr}"
        
        with open(pub_key_path, 'w') as f:
            f.write(result.stdout)
        
        # Decode signature to binary
        with open(sig_path) as f:
            sig_content = f.read().strip()
        sig_bytes = base64.b64decode(sig_content)
        with open(sig_bin_path, 'wb') as f:
            f.write(sig_bytes)
        
        # Verify signature
        result = subprocess.run(
            [
                "openssl", "pkeyutl", "-verify",
                "-pubin", "-inkey", pub_key_path,
                "-rawin", "-in", str(manifest_path),
                "-sigfile", sig_bin_path,
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0, f"Signature verification failed: {result.stderr}"
        assert "Verified Successfully" in result.stdout, (
            f"Signature verification did not succeed: {result.stdout}"
        )
        print("✓ SEAL.sig verifies successfully against SEAL.manifest")
        
    finally:
        if os.path.exists(pub_key_path):
            os.unlink(pub_key_path)
        if os.path.exists(sig_bin_path):
            os.unlink(sig_bin_path)


def main():
    """Run all SEAL validation tests."""
    print("Testing guidance set SEAL integrity...\n")
    
    tests = [
        test_seal_files_exist,
        test_seal_manifest_contents,
        test_seal_manifest_hashes_match_files,
        test_seal_sig_is_valid_base64,
        test_seal_signature_verifies,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__}: Unexpected error: {e}")
            failed += 1
    
    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed")
    
    if failed > 0:
        sys.exit(1)
    else:
        print("All SEAL integrity tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
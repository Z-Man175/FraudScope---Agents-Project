const { expect } = require("chai");
const { ethers } = require("hardhat");

const sha = (s) => ethers.sha256(ethers.toUtf8Bytes(s));
const CONFIRMED = 1;
const ZERO = ethers.ZeroHash;

describe("FraudMemoryRegistry", function () {
  let registry, admin, verifier, outsider, role;
  const rec = sha("record:C17");
  const c1 = sha("case C17 v1 amount=5000");
  const c2 = sha("case C17 v2 amount=5000 corrected");

  beforeEach(async function () {
    [admin, verifier, outsider] = await ethers.getSigners();
    const Registry = await ethers.getContractFactory("FraudMemoryRegistry");
    registry = await Registry.deploy(admin.address);
    role = await registry.VERIFIER_ROLE();
    await registry.connect(admin).grantRole(role, verifier.address);
  });

  it("anchors a confirmed v1 entry and emits EntrySubmitted", async function () {
    await expect(registry.connect(verifier).submitEntry(rec, 1, 0, c1, ZERO, CONFIRMED))
      .to.emit(registry, "EntrySubmitted")
      .withArgs(rec, 1, c1, 0, ZERO, verifier.address);
    const e = await registry.getEntry(rec, 1);
    expect(e.commitment).to.equal(c1);
    expect(e.verifier).to.equal(verifier.address);
    expect(e.attestation).to.equal(CONFIRMED);
    expect(await registry.latestVersion(rec)).to.equal(1);
    expect(await registry.recordCount()).to.equal(1);
    expect(await registry.recordIdAt(0)).to.equal(rec);
  });

  it("verify() is true only for the anchored commitment", async function () {
    await registry.connect(verifier).submitEntry(rec, 1, 0, c1, ZERO, CONFIRMED);
    expect(await registry.verify(rec, 1, c1)).to.equal(true);
    // Bank B recomputes after someone edited 5,000 -> 500: mismatch
    expect(await registry.verify(rec, 1, sha("case C17 v1 amount=500"))).to.equal(false);
    expect(await registry.verify(rec, 2, c1)).to.equal(false); // never anchored
  });

  it("rejects writes from accounts without VERIFIER_ROLE", async function () {
    await expect(
      registry.connect(outsider).submitEntry(rec, 1, 0, c1, ZERO, CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "AccessControlUnauthorizedAccount");
  });

  it("rejects unconfirmed submissions", async function () {
    for (const att of [0, 2, 255]) {
      await expect(registry.connect(verifier).submitEntry(rec, 1, 0, c1, ZERO, att))
        .to.be.revertedWithCustomError(registry, "UnconfirmedOutcome")
        .withArgs(att);
    }
  });

  it("rejects empty record IDs and commitments", async function () {
    await expect(
      registry.connect(verifier).submitEntry(ZERO, 1, 0, c1, ZERO, CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "EmptyValue");
    await expect(
      registry.connect(verifier).submitEntry(rec, 1, 0, ZERO, ZERO, CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "EmptyValue");
  });

  it("rejects duplicate versions", async function () {
    await registry.connect(verifier).submitEntry(rec, 1, 0, c1, ZERO, CONFIRMED);
    await expect(
      registry.connect(verifier).submitEntry(rec, 1, 0, c2, ZERO, CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "DuplicateVersion");
  });

  it("rejects broken version links", async function () {
    // v2 before v1
    await expect(
      registry.connect(verifier).submitEntry(rec, 2, 1, c2, sha("reason"), CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "BrokenVersionLink");
    await registry.connect(verifier).submitEntry(rec, 1, 0, c1, ZERO, CONFIRMED);
    // skipping a version
    await expect(
      registry.connect(verifier).submitEntry(rec, 3, 2, c2, sha("reason"), CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "BrokenVersionLink");
    // wrong prior pointer
    await expect(
      registry.connect(verifier).submitEntry(rec, 2, 0, c2, sha("reason"), CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "BrokenVersionLink");
  });

  it("accepts a correction as v2 linked to v1 and keeps v1 auditable", async function () {
    await registry.connect(verifier).submitEntry(rec, 1, 0, c1, ZERO, CONFIRMED);
    await expect(
      registry.connect(verifier).submitEntry(rec, 2, 1, c2, ZERO, CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "MissingCorrectionReason");

    const reason = sha("analyst correction: wrong recipient attached");
    await registry.connect(verifier).submitEntry(rec, 2, 1, c2, reason, CONFIRMED);
    const v2 = await registry.getEntry(rec, 2);
    expect(v2.priorVersion).to.equal(1);
    expect(v2.priorCommitment).to.equal(c1);
    expect(v2.reasonCommitment).to.equal(reason);
    expect(await registry.verify(rec, 1, c1)).to.equal(true);
    expect(await registry.latestVersion(rec)).to.equal(2);
    expect(await registry.totalEntries()).to.equal(2);
    expect(await registry.recordCount()).to.equal(1);
  });

  it("getEntry reverts for a missing entry", async function () {
    await expect(registry.getEntry(rec, 1)).to.be.revertedWithCustomError(registry, "EntryNotFound");
  });

  it("admin can revoke a verifier", async function () {
    await registry.connect(admin).revokeRole(role, verifier.address);
    await expect(
      registry.connect(verifier).submitEntry(rec, 1, 0, c1, ZERO, CONFIRMED)
    ).to.be.revertedWithCustomError(registry, "AccessControlUnauthorizedAccount");
  });
});

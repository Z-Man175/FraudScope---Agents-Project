// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {AccessControl} from "@openzeppelin/contracts/access/AccessControl.sol";

/// @title FraudScope memory integrity registry ("a shared receipt")
/// @notice Anchors a SHA-256 commitment for every confirmed case version kept in
///         FraudScope's off-chain verified memory. Nothing private goes on chain:
///         only an opaque record ID, the version, the commitment, the prior-version
///         link and the verifier's attestation.
/// @dev The contract checks the attestation, not the real-world truth. A matching
///      commitment proves consistency with an anchored version, never that the
///      evidence or the fraud conclusion was correct.
contract FraudMemoryRegistry is AccessControl {
    /// Accounts allowed to attest confirmed outcomes (the ground-truth oracle in
    /// testing, an analyst/bank verifier key in deployment).
    bytes32 public constant VERIFIER_ROLE = keccak256("VERIFIER_ROLE");

    /// The only attestation the registry accepts: "an authorized source confirmed
    /// the outcome (fraud or legitimate)". The outcome itself stays private and is
    /// bound inside the commitment.
    uint8 public constant ATTEST_CONFIRMED_OUTCOME = 1;

    struct Entry {
        bytes32 commitment; // SHA-256 of the private serialized case package
        bytes32 priorCommitment; // commitment of the version this one supersedes (0 for v1)
        bytes32 reasonCommitment; // SHA-256 of the correction reason (0 for v1)
        uint32 priorVersion; // 0 for v1
        address verifier; // who attested
        uint64 anchoredAt; // block timestamp
        uint8 attestation; // always ATTEST_CONFIRMED_OUTCOME once stored
    }

    mapping(bytes32 => mapping(uint32 => Entry)) private _entries;
    mapping(bytes32 => uint32) public latestVersion;
    bytes32[] private _recordIds;
    uint256 public totalEntries;

    event EntrySubmitted(
        bytes32 indexed recordId,
        uint32 indexed version,
        bytes32 commitment,
        uint32 priorVersion,
        bytes32 reasonCommitment,
        address indexed verifier
    );

    error UnconfirmedOutcome(uint8 attestation);
    error EmptyValue();
    error DuplicateVersion(bytes32 recordId, uint32 version);
    error BrokenVersionLink(bytes32 recordId, uint32 expectedVersion, uint32 expectedPrior);
    error MissingCorrectionReason();
    error EntryNotFound(bytes32 recordId, uint32 version);

    constructor(address admin) {
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
    }

    /// @notice Anchor one confirmed case version.
    /// @param recordId opaque record identifier (never a raw case or account ID)
    /// @param version 1 for a new record, latest+1 for a correction
    /// @param priorVersion must equal the current latest version (0 for v1)
    /// @param commitment SHA-256 of the private case package
    /// @param reasonCommitment SHA-256 of the correction reason; required when version > 1
    /// @param attestation must be ATTEST_CONFIRMED_OUTCOME
    function submitEntry(
        bytes32 recordId,
        uint32 version,
        uint32 priorVersion,
        bytes32 commitment,
        bytes32 reasonCommitment,
        uint8 attestation
    ) external onlyRole(VERIFIER_ROLE) {
        if (attestation != ATTEST_CONFIRMED_OUTCOME) revert UnconfirmedOutcome(attestation);
        if (recordId == bytes32(0) || commitment == bytes32(0)) revert EmptyValue();
        if (_entries[recordId][version].anchoredAt != 0) revert DuplicateVersion(recordId, version);

        uint32 latest = latestVersion[recordId];
        if (version != latest + 1 || priorVersion != latest) {
            revert BrokenVersionLink(recordId, latest + 1, latest);
        }
        if (version > 1 && reasonCommitment == bytes32(0)) revert MissingCorrectionReason();

        bytes32 priorCommitment = latest == 0 ? bytes32(0) : _entries[recordId][latest].commitment;
        _entries[recordId][version] = Entry({
            commitment: commitment,
            priorCommitment: priorCommitment,
            reasonCommitment: reasonCommitment,
            priorVersion: priorVersion,
            verifier: msg.sender,
            anchoredAt: uint64(block.timestamp),
            attestation: attestation
        });
        if (latest == 0) _recordIds.push(recordId);
        latestVersion[recordId] = version;
        totalEntries += 1;

        emit EntrySubmitted(recordId, version, commitment, priorVersion, reasonCommitment, msg.sender);
    }

    /// @notice Read one anchored version. Reverts if it was never anchored.
    function getEntry(bytes32 recordId, uint32 version) external view returns (Entry memory) {
        Entry memory e = _entries[recordId][version];
        if (e.anchoredAt == 0) revert EntryNotFound(recordId, version);
        return e;
    }

    /// @notice True only if this exact commitment is anchored for (recordId, version).
    function verify(bytes32 recordId, uint32 version, bytes32 commitment) external view returns (bool) {
        Entry storage e = _entries[recordId][version];
        return e.anchoredAt != 0 && e.commitment == commitment;
    }

    /// @notice Number of distinct records (for reconciling chain vs storage to find deletions).
    function recordCount() external view returns (uint256) {
        return _recordIds.length;
    }

    function recordIdAt(uint256 index) external view returns (bytes32) {
        return _recordIds[index];
    }
}

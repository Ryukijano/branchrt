# CoW Refcount Remediation Status — F3

**Date:** 2026-12-28 11:28 UTC  
**Scope:** `crates/branchrt-arena/src/cow.rs`, CoW-specific tests, and this report only.  
**Status:** **bookkeeping fix implemented and locally verified; end-to-end arena/state-lifecycle integration remains open.**

---

## 1. Audit finding investigated

F3 in `reports/verification/AUDIT_2026-12-28.md` reported that `CowBlockTable` copied `CowBlock` (including `refcount`) by value. Consequently:

- a fork of a child did not update refcounts visible to the parent or earlier siblings;
- `cow_rebind()` replaced a child entry without decrementing the shared lineage count;
- releasing the parent after that rebind stopped at a stale nonzero count, so the shared slab was never reported for release;
- `release_ref()` allowed the same table to decrement repeatedly because entries were removed only when its local count reached zero.

Inspection confirmed all four defects in the pre-fix implementation.

## 2. Ownership semantics adopted

The implemented minimal ownership model is documented in `crates/branchrt-arena/src/cow.rs:8-21`:

1. **One table entry = one slab reference.** `insert_private` creates a lineage with logical refcount 1.
2. **Sharing only through `fork_shared()`.** Every forked entry shares one `Arc<CowOwnership>` cell. The logical count itself is an `AtomicU32` (`cow.rs:36-103`), making concurrent release accounting thread-safe.
3. **Exact final-release transition.** The decrement compare-exchange loop returns true only for the atomic `1 -> 0` transition. This is deliberately not `Arc::strong_count`, because a check-then-drop strong-count sequence cannot synchronously identify the racing final release.
4. **Release consumes the table entry.** `release_ref` now removes the key on every successful release (`cow.rs:329-351`). A repeated release is an unknown-block error and cannot underflow the shared count.
5. **CoW rebind is an ownership transfer.** `cow_rebind` validates first, allocates the replacement ownership cell before mutation, atomically detaches the old reference, installs a private refcount-1 block, and returns `CowRebindOutcome` (`cow.rs:160-174`, `cow.rs:264-328`). `outcome.release` is `Some(old_slab)` only when the old lineage hit zero.
6. **Failures are ownership-neutral.** Unknown keys, private-unfrozen rebind attempts, dtype mismatch, duplicate replacement slabs, and corrupted zero counts return errors before mutation wherever applicable.
7. **Drop abandons references honestly.** Dropping a table decrements remaining logical counts (`cow.rs:373-384`) so survivors do not stay permanently shared merely because a sibling table object was dropped. Drop cannot call the arena/event backend, so it is not a memory-reclamation mechanism.
8. **Duplicate private ownership is rejected.** Reinserting an existing key or inserting the same slab under another key in one table fails closed (`cow.rs:188-221`) rather than silently overwriting ownership bookkeeping.

Thread-safety choice: `Arc<AtomicU32>` rather than `Rc<Cell<u32>>`, matching the crate's Arc-based `SlabLease` conventions and allowing `CowBlockTable: Send + Sync`. This makes the **accounting** race-safe; it does not linearize high-level fork-versus-write policy decisions (see unresolved risks).

## 3. API compatibility assessment

Method names and the main table lifecycle were preserved, but exact type-level compatibility was not fully possible while reporting terminal ownership correctly:

- `CowBlock` is no longer `Copy`; copying the refcount was the defect being fixed.
- `CowBlock::refcount` changed from a public `u32` field to a `refcount()` method backed by the shared cell (`cow.rs:145-149`).
- `insert_private` now returns `Result<(), BranchError>` so duplicate-key/slab ownership corruption fails closed (`cow.rs:188-221`).
- `cow_rebind` now returns `CowRebindOutcome` rather than a bare `ArenaHandle` (`cow.rs:276-328`). A bare handle cannot represent both "detached from" and "safe to release now"; preserving that exact return type would leave the sole-frozen-owner leak case unsolvable.
- `fork_shared` now takes `&self` rather than `&mut self`; existing `&mut` callers remain source-compatible because mutable references coerce to shared references.

A repository search before editing found no production callers of `fork_shared`, `cow_rebind`, `release_ref`, or `needs_cow` outside `branchrt-arena` tests and the cow module itself. Only the existing CoW integration test required adjustment (`crates/branchrt-arena/tests/arena_tests.rs:96-142`).

## 4. Regression tests added

New CoW-specific integration tests are in `crates/branchrt-arena/tests/cow_tests.rs`:

| Test | Lines | Regression demonstrated |
|---|---:|---|
| `multi_fork_write_release_reclaims_every_slab_exactly_once` | 47-100 | root -> child -> grandchild fork updates all refcounts to 3; rebind detaches exactly one reference; parent/sibling counts drop to 2; final shared and private slabs are released exactly once through real `Arena` event-ordered reclamation; final `slabs().len() == 0` and ledger zero-leak assertion passes |
| `release_is_per_table_and_double_release_cannot_underflow` | 103-128 | one successful release consumes one table entry; repeated release cannot decrement below zero; surviving child becomes exclusive |
| `frozen_private_rebind_reports_final_reference` | 130-151 | frozen refcount-1 block still requires CoW and `CowRebindOutcome.release` reports the final old slab |
| `failed_rebind_does_not_mutate_ownership` | 154-180 | dtype mismatch and non-fresh duplicate replacement slab leave both lineage refcounts at 2 |
| `insert_rejects_duplicate_key_or_slab_instead_of_overwriting_ownership` | 183-210 | key overwrite and duplicate private slab ownership fail closed without changing the original entry |
| `dropping_nonfinal_table_unshares_surviving_table` | 213-229 | dropping a nonfinal table decrements the shared count, restoring exclusive writability to the survivor |
| `concurrent_releases_report_exactly_one_final_reference` | 232-267 | three threads release three forked tables; exactly one observes `Some(shared)` and two observe `None`; compile-time `Send + Sync` assertion included |

A crate unit test at `crates/branchrt-arena/src/cow.rs:406-439` deliberately corrupts a private zero refcount (a state unreachable through the public API) and proves both `release_ref` and `cow_rebind` return a typed underflow error without dropping or replacing the entry.

The pre-existing CoW test in `crates/branchrt-arena/tests/arena_tests.rs:96-142` was corrected: after child rebind, parent release is already the final reference to the original slab.

## 5. Verification evidence

All commands were run from `D:\Projects\branchrt` without network access (`--offline`) and without committing or pushing.

### Tests

```text
cargo +stable-x86_64-pc-windows-gnullvm test -p branchrt-arena --offline
```

Result: **PASS, exit 0**

- unit tests: **3 passed / 0 failed** (including the zero-refcount underflow regression)
- `tests\arena_tests.rs`: **10 passed / 0 failed**
- `tests\cow_tests.rs`: **7 passed / 0 failed**
- doc tests: **0 run**

### Clippy

```text
cargo +stable-x86_64-pc-windows-gnullvm clippy -p branchrt-arena --all-targets --offline -- -D warnings
```

Result: **PASS, exit 0**, no warnings.

### Formatting

```text
rustfmt --edition 2021 --check crates/branchrt-arena/src/cow.rs crates/branchrt-arena/tests/cow_tests.rs crates/branchrt-arena/tests/arena_tests.rs
```

Result: **PASS, exit 0** for every file owned by this task.

```text
cargo fmt -p branchrt-arena -- --check
```

Result: **exit 1 only because of pre-existing out-of-scope formatting drift in `crates/branchrt-arena/src/dlpack.rs` around lines 294 and 411**. The check printed no diff for `cow.rs`, `cow_tests.rs`, or `arena_tests.rs`. A mutating package-wide `cargo fmt -p branchrt-arena` was deliberately not run because it would have edited `dlpack.rs`, which this task explicitly does not own. `dlpack.rs` and `backend.rs` were already modified in the working tree before this task and were not touched.

### Host toolchain note

The default pinned MSVC command (`cargo test -p branchrt-arena --offline`, no `+stable-x86_64-pc-windows-gnullvm`) fails before compiling tests because Git's `C:\Program Files\Git\usr\bin\link.exe` shadows the MSVC linker and emits `link: missing operand`. This is a host PATH/toolchain issue, not a crate failure. The GNU-LLVM toolchain used above is the same Windows toolchain called out in `PLAN.md`.

## 6. Unresolved integration risks

1. **Final-owner drop can still leak memory.** `Drop` correctly abandons logical references for survivors, but `CowBlockTable` does not own the arena, memory backend, stream, or event poller. If the final owning table is dropped without first consuming `release_ref` / `CowRebindOutcome.release` and passing the slab to `Arena::release_slab` + `reclaim_ready`, the device bytes remain allocated. A state/engine-level drain path or central `SlabLease` integration is still required.
2. **No central slab ownership registry.** The table contract requires each slab to be inserted once and shared only through `fork_shared`. Because `ArenaHandle` is `Copy`, two independently constructed tables can still track the same handle outside this contract. The cow module cannot detect cross-lineage aliasing without a central registry in the arena/slab layer (outside this task's edit scope).
3. **DLPack/external leases are not represented.** Any future DLPack export or external `SlabLease` clone that extends slab lifetime must be represented in the same ownership lifecycle, or the cow table's final-release signal will be necessary but not sufficient for actual reclamation safety.
4. **Fork-versus-write policy race remains integration-owned.** The atomic count makes final release reporting race-safe, but `needs_cow` is inherently a snapshot. If one task forks a lineage while another is deciding to write, the scheduler/state layer must serialize that high-level decision. The cow table itself does not implement a write lock.
5. **Frozen metadata is copied at fork time.** `mark_frozen` documents a freeze-before-share contract (`cow.rs:222-236`). The authoritative write barrier remains `Slab::is_frozen` in the arena. If post-fork freezing becomes a required lifecycle operation, frozen state should move into shared slab/lease metadata rather than table-local copied metadata.
6. **No bulk drain API yet.** Tests drain known keys explicitly. Production state teardown will need either tracked key sets or a purpose-built drain API that returns all final slabs for stream-ordered release. Adding that API was not necessary for the F3 bookkeeping fix.
7. **Refcount overflow is panic-before-mutation.** `u32::MAX` live table references is not practically representable in memory, but `fork_shared` cannot return a typed error without another API break. The implementation panics before mutating the count rather than wrapping or saturating into a silent leak (`cow.rs:59-78`).

## 7. Conclusion

F3's root cause is fixed in the cow bookkeeping layer: fork lineages now share one atomic logical refcount, rebind detaches exactly one reference, release consumes exactly one table entry, final-release reporting is race-safe, duplicate ownership injection fails closed, and regression tests demonstrate zero-leak reclamation through the real arena test backend. This does **not** by itself complete end-to-end runtime memory safety; the state/arena integration must consume final-release outcomes and enforce the single-insertion ownership contract.

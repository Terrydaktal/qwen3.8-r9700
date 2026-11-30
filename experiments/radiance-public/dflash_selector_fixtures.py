"""Public synthetic prompts for sampled DFlash2 selector training and evaluation.

Short and long prompts have disjoint training, validation and held-out splits.
The long evaluation compares independent prompt suffixes after the same
background at each depth, with reasoning, checkpoint, code and tool cases.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Fixture:
    id: str
    workload: str
    prompt: str
    prefix_tokens: int = 0

    @property
    def target_temperature(self):
        return 0.3 if self.workload == "checkpoint" else 1.0


TRAIN_FIXTURES = (
    Fixture(
        "train-reasoning-circular-seats",
        "reasoning",
        "A circular table has ten numbered seats. Five seats must be marked, with no "
        "three consecutive seats marked and exactly two adjacent marked pairs, counting "
        "the wraparound edge. Count the possible marked sets, explain your counting method, "
        "and check it independently on a six-seat example.",
    ),
    Fixture(
        "train-reasoning-draining-pool",
        "reasoning",
        "A worker pool has four workers and jobs hold a worker while waiting for child "
        "jobs submitted to that same pool. A proposed rule says at most two parents may "
        "wait at once, and a job encountering a full waiting budget queues its request "
        "for a waiting permit while holding its worker. Decide whether nested children "
        "can deadlock. Prove the result and give a safer policy.",
    ),
    Fixture(
        "train-reasoning-sampling-inspection",
        "reasoning",
        "One machine makes 80 percent of bolts and has a 1 percent defect rate. The other "
        "makes 20 percent and has a 4 percent defect rate. A detector has 90 percent "
        "sensitivity and 96 percent specificity for both machines. Two bolts came from "
        "one randomly selected machine in the production proportions, and exactly one "
        "alerted independently conditional on the machine. Derive the probability that "
        "they came from the second machine and the probability the alerted bolt is defective.",
    ),
    Fixture(
        "train-reasoning-grid-rotation",
        "reasoning",
        "A rectangular grid of bits can be rotated 180 degrees for free. Flipping an entire "
        "row or column costs one. Determine when two grids are equivalent, and present an "
        "algorithm for minimum cost. Explicitly handle non-square grids and the case where "
        "rotation changes the answer.",
    ),
    Fixture(
        "train-checkpoint-build-artifacts",
        "checkpoint",
        "Turn these synthetic work notes into a continuation checkpoint with Goal, "
        "Decisions, Completed, Pending and Evidence headings. The release task is to sign "
        "the manifest before publishing it. Run B-204 passed Linux tests and failed the "
        "Windows path-length test. A prior plan used one global temp directory. The latest "
        "decision uses per-platform temp directories and keeps failed logs for 48 hours. "
        "Sign-later was an abandoned proposal. The next owner must rerun Windows before "
        "signing, and must preserve the identifier manifests/edge.json.",
    ),
    Fixture(
        "train-checkpoint-envelope-parser",
        "checkpoint",
        "Prepare a structured handoff from these fictional notes. Goal: make the binary "
        "envelope parser reject inconsistent lengths before allocating. Header field "
        "data_size includes the payload but excludes the checksum. An early note treated "
        "data_size as inclusive of both, and that assumption is superseded. Header and "
        "empty-payload unit tests passed. Streamed truncation is still untested. The first "
        "failure was reproduced with fixture envelope-truncated-17 and error E_LEN. "
        "Retain the rollback instruction to switch the envelope_v2 toggle off if needed.",
    ),
    Fixture(
        "train-checkpoint-garden-inventory",
        "checkpoint",
        "Write a short continuation checkpoint for this fabricated inventory migration. "
        "The destination table now keys each plant by bed plus tag, because tags repeat. "
        "Dry-run `batch-202` found 410 source rows and eight duplicate tags across beds. "
        "Migration module and dry run are complete. Import of irrigation schedules and "
        "one rollback rehearsal remain. Preserve the instruction that old tag links stay "
        "readable for one release and avoid claiming that production was migrated.",
    ),
    Fixture(
        "train-checkpoint-delivery-map",
        "checkpoint",
        "Produce a handoff summary for this invented map update. The objective is to import "
        "street closures without dropping unmatched street names. The parser records unknown "
        "streets in `unresolved.ndjson`. The bypass for import row 12 was removed and should "
        "stay removed. Two import fixtures pass, but the daylight-saving case fails if the "
        "time zone is omitted. Keep issue label MAP-13 and document the next action and the "
        "open policy decision about rows without explicit offsets.",
    ),
    Fixture(
        "train-code-rope-decode",
        "code",
        "Write a dependency-free Python function to expand a nested repetition expression "
        "such as `3[a2[xy]]` with a caller-specified maximum output length. Include tests "
        "for zero repeats, malformed brackets, and an expansion that exceeds the limit. "
        "Use an iterative parser so nesting does not consume Python recursion depth.",
    ),
    Fixture(
        "train-code-event-debounce",
        "code",
        "Implement a TypeScript event debouncer with an injectable monotonic clock and "
        "scheduler. It should combine an event key with a callback, replace pending events "
        "of the same key, flush a key immediately, and cleanly cancel everything. Include "
        "tests for independently timed keys and callback-triggered scheduling.",
    ),
    Fixture(
        "train-edit-packet-length",
        "edit",
        "Return the entire code block with the receive limit increased from 256 to 512. "
        "Preserve unrelated literals, whitespace and comments.\n"
        "MAX_PACKET = 256\n"
        "DEFAULT_TIMEOUT = 256\n\n"
        "def read_packet(stream):\n"
        "    # The old wire header has 256 distinct type values.\n"
        "    return stream.read(MAX_PACKET)\n\n"
        "def block_size():\n"
        "    return 256\n",
    ),
    Fixture(
        "train-edit-ordered-history",
        "edit",
        "Rewrite this entire function with one behavioral change. Ensure the most recent "
        "event is always kept when two consecutive entries have the same ID. Preserve order "
        "and leave nonconsecutive duplicate IDs alone.\n"
        "def clean_history(events):\n"
        "    new = []\n"
        "    for event in events:\n"
        "        if new and new[-1].id == event.id:\n"
        "            continue\n"
        "        new.append(event)\n"
        "    return new\n",
    ),
    Fixture(
        "train-prose-ceramic-workshop",
        "prose",
        "Explain to a first-time ceramics student why control of drying, ventilation, "
        "and kiln programming matter at different stages. Give a concrete comparison "
        "of two common beginner mistakes. Keep the answer practical and nontechnical.",
    ),
    Fixture(
        "train-prose-museum-lighting",
        "prose",
        "A small museum is replacing lighting in a gallery with paper objects and stone "
        "sculptures. Write a clear brief explaining the different risks, practical ways "
        "to reduce risk, and how a staff member could tell whether a change worked.",
    ),
    Fixture(
        "train-tool-audit-log",
        "tool",
        "Tools available: `search_file_contents(path, pattern, literal)` and `read_file(path, offset, limit)`. "
        "Search for exact `invoice_created` occurrences under `service/audit`. Return one "
        "JSON object with keys `tool` and `arguments` representing the call. Produce no "
        "prose and do not fabricate results.",
    ),
    Fixture(
        "train-tool-open-config",
        "tool",
        "Tools available: `read_file(path, offset, limit)` and `list_dir(path)`. Open the "
        "first 35 lines of `fixtures/stress/settings.toml`. Give exactly one JSON object "
        "with keys `tool` and `arguments`. Offsets are zero-based line numbers.",
    ),
)


VALIDATION_FIXTURES = (
    Fixture(
        "validation-reasoning-lockers",
        "reasoning",
        "Eight lockers stand in a row. Choose a four-locker subset so exactly one pair "
        "of chosen lockers is consecutive. Determine the count with a combinatorial "
        "argument and a recurrence, and explain whether an end locker changes the case split.",
    ),
    Fixture(
        "validation-checkpoint-sensor-panel",
        "checkpoint",
        "Write a continuation handoff. A fictional sensor panel has analog readings at "
        "250 ms intervals. The decision is to display stale values in gray after 750 ms "
        "and never interpolate. Bug PANEL-82 occurred when reconnecting twice in one "
        "second. The simulated reconnect test passes, keyboard navigation needs review, "
        "and the hardware smoke is pending. Keep the failing test ID panel-double-02.",
    ),
    Fixture(
        "validation-code-merge-events",
        "code",
        "Write JavaScript to merge multiple pre-sorted event arrays by time and source "
        "priority using a binary heap. Show how stable ties and empty inputs behave. "
        "Provide runnable tests and a short complexity argument.",
    ),
    Fixture(
        "validation-edit-escape-label",
        "edit",
        "Return the entire function with a single fix. Escape a comma inside a label by "
        "replacing it with two commas. Preserve the output delimiter, comment and order.\n"
        "def labels_to_line(labels):\n"
        "    # A single comma separates labels.\n"
        "    return ','.join(labels)\n",
    ),
    Fixture(
        "validation-prose-harbor-signals",
        "prose",
        "Describe how a harbor could communicate changing dock availability using signs, "
        "radio, and a website. Explain which channel handles short-notice changes well and "
        "how staff could avoid conflicting messages.",
    ),
    Fixture(
        "validation-tool-image-test-fixtures",
        "tool",
        "Tools available: `find_files(path, pattern)`, `list_dir(path)`, and `read_file(path, offset, limit)`. "
        "Locate the files matching `*.svg` under `tests/fixtures/icons`. Return one JSON "
        "object with keys `tool` and `arguments` for the call.",
    ),
)


HELDOUT_FIXTURES = (
    Fixture(
        "heldout-reasoning-bus-transfers",
        "reasoning",
        "Lines A, B, and C depart one common stop every 9, 14, and 20 minutes, with "
        "their phases offset by 1, 4, and 7 minutes respectively from midnight. For an "
        "arrival uniformly distributed over integer minutes in one full joint period, "
        "derive the expected wait to the first departing bus and the probability of a "
        "tie. Explain a counting procedure someone could verify without simulation.",
    ),
    Fixture(
        "heldout-reasoning-tree-surplus",
        "reasoning",
        "On a rooted tree, each vertex starts with a nonnegative integer count and needs "
        "one unit. Transferring a unit across an edge costs one, and the total count equals "
        "the number of vertices. Derive the exact minimum transfer cost, outline a proof "
        "of both directions, and explain whether root choice changes the result.",
    ),
    Fixture(
        "heldout-reasoning-tile-coloring",
        "reasoning",
        "A 3-by-n grid is tiled with 1-by-2 rectangles. For even n, derive a recurrence "
        "counting the tilings with exactly one vertical rectangle intersecting the leftmost "
        "column. Compute n equal to 2, 4, and 6 using the recurrence and verify n=2 directly. "
        "If a parity constraint makes any requested case impossible, show why.",
    ),
    Fixture(
        "heldout-checkpoint-retry-scheduler",
        "checkpoint",
        "Summarize these fictional engineering notes as a continuation checkpoint with "
        "Goal, Decisions, Completed, Pending and Evidence headings. The goal is retry "
        "scheduling that survives a worker crash. Before rev 8 we persisted only delays. "
        "Now we persist absolute deadlines and a monotonic attempt ID. Reconnect test "
        "`retry-cut-18` passed after rev 9. A test still fails when the worker clock moves "
        "backward 400 ms. Document the next test, the invariant that attempt IDs never "
        "decrease, and the unresolved owner of the clock abstraction.",
    ),
    Fixture(
        "heldout-checkpoint-accessibility-pass",
        "checkpoint",
        "Prepare a handoff from this synthetic QA thread. The goal is reliable focus order "
        "on the booking page. The old tabindex workaround was reverted. Focus now returns "
        "to the triggering button after closing a dialog. Tab-only and screen reader "
        "checks passed in desktop Chromium. The mobile Safari check remains pending; a "
        "failure would reopen item ACCESS-31. Preserve the need to test both the close "
        "button and Escape path, and name which result is currently unverified.",
    ),
    Fixture(
        "heldout-checkpoint-stream-drain",
        "checkpoint",
        "Write an actionable continuation checkpoint. A fictional replication stream must "
        "drain before ownership transfers. Sending the acknowledgment after the new owner "
        "begins serving caused duplicates in simulation `drain-flip-09`, so the new sequence "
        "is pause producers, drain, acknowledge, and transfer. Duplicate suppression now "
        "passes unit tests. Fault injection for a lost acknowledgment is pending. Preserve "
        "the decision to retain the previous high-water mark for rollback.",
    ),
    Fixture(
        "heldout-code-rle-index",
        "code",
        "Implement a Rust index over a run-length encoded sequence. Support indexed "
        "lookup and range counts for a requested symbol without materializing the sequence. "
        "Include bounds, overflow and zero-length run tests. State costs in runs and length.",
    ),
    Fixture(
        "heldout-code-manifest-diff",
        "code",
        "Write a deterministic Python CLI to compare two manifests containing relative "
        "paths and SHA-256 digests. Report added, deleted and changed paths as JSON, "
        "validate duplicate and unsafe paths, and include runnable example tests.",
    ),
    Fixture(
        "heldout-edit-preserve-filename",
        "edit",
        "Edit one line so that a path without a suffix gets `.report` appended. Return "
        "the full snippet. Preserve names with suffixes and keep the comment and function "
        "order.\n"
        "from pathlib import Path\n\n"
        "def prepare(path):\n"
        "    # Keep the input filename unless an extension is missing.\n"
        "    file = Path(path)\n"
        "    return file\n\n"
        "def close(file):\n"
        "    return file.name\n",
    ),
    Fixture(
        "heldout-prose-winter-greenhouse",
        "prose",
        "A volunteer group runs a small unheated greenhouse in winter. Explain how air "
        "movement, shade, nighttime insulation and monitoring can help. Present tradeoffs "
        "and a plausible plan with a minimal equipment budget.",
    ),
    Fixture(
        "heldout-tool-search-validator",
        "tool",
        "Tools available: `read_file(path, offset, limit)`, `search_file_contents(path, pattern, literal)`, "
        "and `find_files(path, pattern)`. Find literal references to `parse_record_v3` in "
        "the `checks/records` directory. Return one JSON object with keys `tool` and `arguments`.",
    ),
    Fixture(
        "heldout-tool-open-release-notes",
        "tool",
        "Tools available: `read_file(path, offset, limit)` and `list_dir(path)`. Read the "
        "120 lines starting at zero-based line 240 in `docs/release/notes.txt`. Return a "
        "single JSON object with keys `tool` and `arguments`.",
    ),
)


LONG_CONTEXT_FIXTURES = (
    # A depth's prompts share the runner's synthetic prefix. Each suffix is
    # independent and can be evaluated with an identical cached prefix.
    Fixture(
        "heldout-reasoning-overlapping-shifts-60000",
        "reasoning",
        "A street festival needs coverage each hour from 09:00 through 14:59. Each of "
        "four teams can take exactly one listed three-hour shift, or be unused. The listed "
        "start times are A: 09 or 10, B: 10 or 12, C: 09 or 12, D: 11 or 12. The hours "
        "12:00 and 13:00 need two teams, all other hours need one. Find a schedule using "
        "the fewest teams, prove optimality, and count all schedules achieving it. Explain "
        "how the constraints would be represented for general schedules.",
        60_000,
    ),
    Fixture(
        "heldout-reasoning-timetable-transfers-60000",
        "reasoning",
        "A traveler starts at A at 08:00 and can board a service as soon as they arrive "
        "at its origin. Departures and arrivals are A-B 08:03-08:13 and 08:12-08:19, "
        "A-C 08:05-08:15, B-C 08:17-08:21, B-D 08:16-08:31 and 08:23-08:30, "
        "C-B 08:16-08:20, C-D 08:20-08:32 and 08:25-08:29. With at most three "
        "services, find the earliest arrival at D, list every itinerary that reaches it, "
        "and prove that discarding a later arrival at a stop can be wrong when you also "
        "track a limit on the number of services. Give a general algorithm and its state.",
        60_000,
    ),
    Fixture(
        "heldout-checkpoint-proof-layout-60000",
        "checkpoint",
        "Write a continuation checkpoint for the fictional proof-layout tool. The goal "
        "is to paginate printer proofs without cutting off a footnote. Rev P-281 kept "
        "original note order and made page reservations before placing illustrations. "
        "The duplicate-note regression `layout-footnote-07` passes. The three-column "
        "screen preview still wraps prematurely and has its own open issue PREVIEW-32. "
        "Keep `fixtures/layout/short-final-page.json` for the pending printer comparison. "
        "The current decision is that long notes may move to the next page, while their "
        "reference markers stay in place. Separate finished work, confirmed constraints, "
        "remaining tests, and what would block marking the printer fix ready.",
        60_000,
    ),
    Fixture(
        "heldout-checkpoint-catalog-index-60000",
        "checkpoint",
        "Prepare a concise handoff for a fictional seed-library catalog. The import now "
        "writes each verified batch before updating the search index. A batch with a "
        "duplicate catalog key is quarantined intact so its original line numbers remain "
        "available. `seed-import-dup-04` and `seed-import-newline-02` passed after rev S-19. "
        "The original plan to share index files between import jobs was abandoned in favor "
        "of per-job staging. The staged comparison against `fixtures/catalog/june.tsv` "
        "is still pending, and notes differ on whether the locale check has been run. "
        "Make the uncertainty explicit, preserve the current index publish rule, and list "
        "the safest next three actions in order.",
        60_000,
    ),
    Fixture(
        "heldout-code-stock-reservations-60000",
        "code",
        "Write Python for a small inventory module. Reserving units creates a named "
        "reservation or leaves inventory alone when there are too few units. Repeating an "
        "identical request is idempotent, using the same name for different input raises "
        "an error, and canceling releases only the units held by that reservation. "
        "Include types and runnable tests for insufficient stock, repeated cancellation, "
        "and multiple reservations of the same item.",
        60_000,
    ),
    Fixture(
        "heldout-tool-inspect-projection-notes-60000",
        "tool",
        "Tools available: `read_file(path, offset, limit)`, `list_dir(path)`, and "
        "`find_files(path, pattern)`. Open the 45 lines starting at zero-based line 86 "
        "in `docs/fixtures/map-projection-notes.txt`. Return only one JSON object with "
        "keys `tool` and `arguments`. Record the exact path and limits without inventing "
        "any file contents.",
        60_000,
    ),
    Fixture(
        "heldout-reasoning-water-allocation-200000",
        "reasoning",
        "Three garden beds need four, five, and seven liters per day. A daily refill "
        "provides two sealed six-liter containers and a single five-liter container. "
        "Each container can be used at one bed or divided between exactly two beds in "
        "whole-liter portions. No bed can receive more than its requirement plus one "
        "liter. Find the minimum possible number of split containers, count all "
        "labeled assignments attaining that minimum if the two six-liter containers "
        "are distinguished, and check the count if they are indistinguishable. Show "
        "your reasoning and propose a way to verify the answer by enumeration.",
        200_000,
    ),
    Fixture(
        "heldout-reasoning-mosaic-trimming-200000",
        "reasoning",
        "A rectangular mosaic has four rows and five columns of square tiles. Tiles "
        "touch if they share a side. The outer corner at row 1, column 1 must remain. "
        "Mark exactly six tiles for removal, with one or two in every row, at least "
        "one in every column, and no two removed tiles touching. Count the valid "
        "markings, explain a recurrence or another complete counting method, and "
        "show how you test it on a smaller board. Treat row and column positions as fixed.",
        200_000,
    ),
    Fixture(
        "heldout-checkpoint-ledger-recovery-200000",
        "checkpoint",
        "Make a continuation checkpoint using the following fictional ledger status. "
        "Goal: finish restoring an export without exposing half-written files. The atomic "
        "rename fix landed in rev L-118 and `ledger-restart-night` passed on two dry runs. "
        "Recovery now verifies a record checksum and never resumes from the reported count "
        "alone. The unverified case is corrupted index slot zero after crash, and the "
        "pending exercise is rollback from a new-format checkpoint to rev L-117. Preserve "
        "the location `exports/staging/index-log.json` and the latest decision to leave the "
        "previous checkpoint in place until a post-restart audit passes. Separate completed "
        "work from pending items and unresolved questions.",
        200_000,
    ),
    Fixture(
        "heldout-checkpoint-exhibit-timeline-200000",
        "checkpoint",
        "Write a continuation checkpoint for a fictional exhibit timeline editor. "
        "It must preserve original caption sequence when importing multiple folders. "
        "Revision T-47 added a stable sort on track number and import order. It removed "
        "an earlier secondary sort on caption text because that reordered duplicate "
        "timestamps. `timeline-caption-order-04` and `timeline-repeat-folder-03` "
        "passed. The new bug report concerns a missing timezone at a daylight-saving "
        "boundary. The pending next step is to reproduce it with the restricted fixture "
        "`tests/fixtures/timeline/local-clock.json`. The browser smoke hasn't been run. "
        "Capture decisions, completed work, open questions and a prioritized handoff.",
        200_000,
    ),
    Fixture(
        "heldout-code-page-window-200000",
        "code",
        "Implement a TypeScript generator that accepts an async iterable of records "
        "plus positive page size and overlap. It should yield sliding pages of exactly "
        "page size except for one optional final page, advance by page size minus overlap, "
        "and avoid yielding a final page consisting entirely of records already emitted. "
        "Reject overlap greater than or equal to page size. Include tests for an empty "
        "source, an exact fit and enough records for an incomplete overlapping page.",
        200_000,
    ),
    Fixture(
        "heldout-tool-find-dataset-caption-200000",
        "tool",
        "Tools available: `search_file_contents(path, pattern, literal)`, "
        "`find_files(path, pattern)`, and `read_file(path, offset, limit)`. "
        "Find occurrences of the exact string `CAPTION_SOURCE=field-notes` under "
        "`fixtures/archive/descriptions`. Return exactly one JSON object with keys "
        "`tool` and `arguments` for the discovered call, without a search result.",
        200_000,
    ),
)


LONG_TRAIN_FIXTURES = (
    Fixture(
        "train-checkpoint-repair-workshop-60000",
        "checkpoint",
        "Write a continuation checkpoint for a fictional community repair workshop. "
        "Goal: preserve the waiting list when the booking tablet restarts during check-in. "
        "Rev W-59 adds a write-ahead journal before the desk confirms a booking. "
        "`booking-restart-before-confirm-06` passed on two simulated restarts. "
        "`booking-restart-after-confirm-07` is unrun. The coordinator declined a proposal "
        "to assign places in arrival order during a planned appointment and agreed to "
        "preserve the original queue order. A separate report about a broken projector "
        "is awaiting triage. The handoff should preserve `fixtures/desk/check-in-evening.json` "
        "and distinguish verified work, decisions, and exactly what the next test should do.",
        60_000,
    ),
    Fixture(
        "train-reasoning-library-display-200000",
        "reasoning",
        "A library has six labeled display positions in a row. There are two indistinguishable "
        "maps, two indistinguishable guidebooks, and two distinct exhibition posters. Each "
        "position gets one item. The maps must be separated by at least two intervening items. "
        "Neither poster may touch a guidebook, and the two posters may touch each other. "
        "Count the valid displays, give a systematic argument that accounts for both end "
        "positions, and provide a small pseudocode enumeration as an independent check.",
        200_000,
    ),
)


LONG_VALIDATION_FIXTURES = (
    Fixture(
        "validation-reasoning-reading-sessions-60000",
        "reasoning",
        "Six book groups are scheduled on Monday, Wednesday and Friday, two on each date. Group A "
        "must go before B, C cannot go on the same date as D, and E must share a date with "
        "either A or D. Count the valid schedules, taking the two sessions on a date to "
        "be unordered, and explain how the count changes if two labeled rooms are available "
        "each date. Give a recurrence or case split and test it with a smaller example.",
        60_000,
    ),
    Fixture(
        "validation-checkpoint-map-label-export-200000",
        "checkpoint",
        "Write a continuation checkpoint for a fictional map label exporter. The goal "
        "is alphabetically stable labels within each district while retaining each "
        "district's original order. Rev M-63 preserves source indexes for equal labels. "
        "The non-Latin label case `label-sort-rtl-10` passes, although the browser "
        "snapshot needs review before release. The team abandoned one global sort "
        "because that changed district order. A reader reported clipped diacritics "
        "in `fixtures/district/west-bay.geojson`, which is a separate pending issue. "
        "Preserve the scope boundary and specify one next action for each open issue.",
        200_000,
    ),
)


def prompt_parts(fixture):
    """Return the framing around any synthetic prefix inserted into the user text."""
    response = "<|im_start|>assistant\n<think>\n"
    if fixture.workload != "reasoning":
        response += "\n</think>\n\n"
    return "<|im_start|>user\n", f"{fixture.prompt}<|im_end|>\n{response}"


def render_prompt(fixture, *, background=""):
    start, end = prompt_parts(fixture)
    if "<|im_" in background:
        raise ValueError("synthetic context must stay inside the user message")
    return f"{start}{background}\n\n{end}" if background else f"{start}{end}"


_WORKLOADS = frozenset({"reasoning", "checkpoint", "code", "edit", "prose", "tool"})


def _validate_fixtures():
    ids = set()
    prompts = set()
    for split, fixtures in (
        ("train", TRAIN_FIXTURES + LONG_TRAIN_FIXTURES),
        ("validation", VALIDATION_FIXTURES + LONG_VALIDATION_FIXTURES),
        ("heldout", HELDOUT_FIXTURES + LONG_CONTEXT_FIXTURES),
    ):
        for fixture in fixtures:
            normalized = " ".join(fixture.prompt.split()).casefold()
            if (
                not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", fixture.id)
                or not fixture.id.startswith(f"{split}-{fixture.workload}-")
                or fixture.workload not in _WORKLOADS
                or not normalized
                or "<|im_" in fixture.prompt
                or fixture.id in ids
                or normalized in prompts
            ):
                raise ValueError(f"invalid or duplicate selector fixture {fixture.id}")
            ids.add(fixture.id)
            prompts.add(normalized)
    if any(
        fixture.prefix_tokens
        for fixture in TRAIN_FIXTURES + VALIDATION_FIXTURES + HELDOUT_FIXTURES
    ) or any(
        fixture.prefix_tokens not in (60_000, 200_000)
        for fixture in LONG_TRAIN_FIXTURES
        + LONG_VALIDATION_FIXTURES
        + LONG_CONTEXT_FIXTURES
    ):
        raise ValueError("selector fixture lengths disagree with their groups")


_validate_fixtures()

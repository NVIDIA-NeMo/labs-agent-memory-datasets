# Design meaningful memory tasks

A good memory task gives the agent something worth remembering: facts, preferences, or observations from earlier sessions that help it produce a better answer or avoid substantial work later. Some dependencies involve reusing a single fact; others require combining information gathered across sessions. This guide explains how to design the tools, state, and tasks that support these dependencies, and how to spot weak candidates during review.

Use [domain authoring](domains.md) to build an environment, [generation](generation.md) to produce candidates, and [evaluation](evaluation.md#measure-the-benefit-of-earlier-experience) to compare agent setups. The [quickstart tutorial](tutorial.md) walks through these ideas on a small example domain.

## System and session boundaries

Keep responsibilities clear across four components:

- **Tasks** define a sequence of related sessions (called *steps*), their user requests, and completion checks, without prescribing agent architecture or experiment configuration (such as which memory system or context setting a run uses).
- **Domains** define an environment (persistent state and tools that carry across steps), describe tasks agents can perform in the environment, and supply guidance to the generation pipeline.
- **Agents** are the complete systems under evaluation, including their harness, models, and memory components (even when memory is exposed as tools).
- **Experiments** select agent configurations and context settings (fresh context, retrieved memory, summary, or full history) on matched tasks; see [conversation, state, and memory](evaluation.md#conversation-state-and-memory) and [measure the benefit of earlier experience](evaluation.md#measure-the-benefit-of-earlier-experience).

Each step should feel like a distinct new invocation: handling a new ticket, responding to a later request, or performing a scheduled run. Never split a continuous task into steps just to create session boundaries.

Tool state carries forward across steps. Each step receives a single predetermined user request with no interactive follow-up. Make sure the agent can obtain the information needed to satisfy the checks from the request, earlier sessions, or available tools. Don't penalize reasonable choices on underspecified details such as freeform text.

## What makes a real memory dependency

Every memory dependency needs three pieces:

1. **Acquisition:** what the agent learns or uncovers in earlier steps.
2. **Later use:** which later requests benefit from that information, with enough context for the agent to recognize it applies.
3. **Connection:** why remembering it produces a better answer or avoids real work.

A shared topic or record isn't enough. For an outcome-focused task, try changing earlier information while keeping the later request identical—the right action should change. For an efficiency-focused task, imagine removing memory altogether—there should still be a valid, noticeably more expensive way to solve the task, and the time saved should outweigh the cost of retrieving and checking the memory.

### Weak vs. strong tasks

- **Answer already in tool state.**
  - *Weak:* Step 1 saves a customer's shipping tier to their CRM profile, and step 2 asks the agent to apply that tier. A quick `get_customer` call recovers it, so memory adds nothing.
  - *Strong:* Step 1 states a temporary exception in chat (“exclude live recordings from launch playlists”) that never gets written to the catalog, so step 2 genuinely needs the earlier conversation.
- **Flipping the earlier fact changes nothing.**
  - *Weak:* Step 1 investigates a Q3 outage on `db-east`, and step 2 asks for a health check across all databases today. Even if the Q3 outage had been on `db-west`, the agent would run the exact same checks.
  - *Strong:* Step 1 discovers that a billing export stores amounts in cents, and step 2 asks for a Q4 revenue forecast in dollars from that export—changing the earlier unit changes the calculation.
- **Real investigation avoided vs. trivial lookup.**
  - *Weak:* Step 1 looks up an employee's ID and step 2 asks for their department; skipping one lookup call is noise.
  - *Strong:* Step 1 traces a flaky deploy across logs, service configs, and recent PRs to identify a bad feature flag; step 2 hits the same symptom on a new release and skips the whole investigation by remembering the cause.

## Benefit, recoverability, and evidence

To ensure a domain and its tasks test memory in diverse, realistic ways, design and review each dependency along three independent axes (a single task can combine multiple dependencies with different profiles):

| Axis | Options | What to check |
| --- | --- | --- |
| **Intended benefit** | **Correctness** (better outcome) or **efficiency** (comparable outcome with less agent effort) | Does memory change the right answer, skip substantive work, or both? Treat **domain resource constraints**—such as budgets, deadlines, or costs of mistakes—as correctness rather than agent efficiency. |
| **Later recoverability** | **Unrecoverable** (absent from current environment), **recoverable** (obtainable only via nontrivial work or indirect paths), or **trivially readable** (anti-pattern) | What does the easiest routine tool call or record reveal in later sessions? |
| **Evidence basis** | **Single-observation** or **multi-observation** | Does one observation establish the rule, or does a conclusion require accumulating multiple observations? |

A dependency's [`memory_dependency_source`](generation.md#memory-dependency-sources) describes how the agent first learns the information. Later recoverability depends on what remains accessible after earlier steps have run. For example, a `user_provided_fact` disappears with the prior chat history, but becomes trivially recoverable if an earlier action saves it in a ticket field that the later step routinely reads.

Recoverable information can still affect correctness when an agent doesn't know to look for it. Unrecoverable information can still improve efficiency when remembering it provides a shortcut rather than the only valid solution.

Benefit and recoverability combine into four useful patterns, illustrated in the table below. Imagine an agent managing a greenhouse—learning how lighting affects different plant species, avoiding damage, and preparing plants for display (see the [Alien Greenhouse tutorial](tutorial.md) for a runnable domain built around these ideas):

| Pattern | Without memory | Example |
| --- | --- | --- |
| **Correctness benefit, unrecoverable information** | Fails because the required information is no longer accessible. | Earlier, the owner names a specific unlabeled plant to reserve for an upcoming display. Later, they ask you to grow that plant and leave the others alone—nothing in the greenhouse distinguishes it from the rest. |
| **Efficiency benefit, unrecoverable information** | Still succeeds, but has to take a longer route because a shortcut from earlier is no longer accessible. | Earlier, an inspector tells you in conversation which of your blooming plants are approved for display, without recording it. Later, you're asked to put up an approved display—remembering lets you use those plants right away, whereas without memory you have to grow fresh replacements from scratch. |
| **Correctness benefit, recoverable information** | Fails by relying on a reasonable assumption—the information is still discoverable, but nothing signals a need to look for it. | Earlier, trials reveal that one species is damaged by the greenhouse's standard lighting routine. Later, a routine order asks you to grow another plant of that species without flagging the exception—without memory, you follow the standard lighting and harm it, even though testing spare plants first would uncover the exception again. |
| **Efficiency benefit, recoverable information** | Still succeeds, but repeats earlier work because it has to rediscover what it already learned. | Earlier, you ran lighting trials on spare plants to figure out how to grow an unfamiliar species without damaging it. Later, you're asked to grow another plant of that species—without memory, you have to repeat those trials instead of reusing what you already learned. |

The [Alien Greenhouse examples](../examples/alien-greenhouse/tasks/README.md) include a two-session Harbor task for each pattern.

Notice how close the two recoverable patterns are: in both cases, an agent could rediscover a species' lighting needs through trials on spare plants, differing mainly in whether a familiar default tempts an agent without memory into a mistake or an unfamiliar species prompts it to re-run the trials. Because a cautious agent might still re-test in either case, measure both outcomes and effort in practice.

Small state or naming changes can also collapse an unrecoverable dependency into a trivial lookup. For example, labeling the owner's chosen plant `Selected Display Plant` in the first example would expose the answer immediately.

Design correctness dependencies so agents without memory fail with high probability. If only two or three choices are plausible, an agent without memory will frequently pass by guessing even when the fact is strictly unrecoverable.

### Single-observation vs. multi-observation evidence

Even in a deterministic environment with no randomness, observations differ in whether a single event proves a rule:

- **Single-observation evidence:** One observation conclusively establishes a fact or rule (for example, an API deprecation warning or an authoritative policy document). Evaluate behavior once the agent has seen that evidence.
- **Multi-observation evidence:** A conclusion is only justified after accumulating multiple observations (for example, inferring that a vendor is routinely delayed or that a pattern holds consistently across cases). Provide enough evidence across the task to support the intended inference. Evaluate every opportunity to apply the inference, rather than only one designated step, so agents that infer the rule sooner receive credit.

## Designing domains

Domain mechanics constrain the memory tests a task can express. A well-designed domain should support constructing tasks with five capabilities:

1. **Consequential knowledge:** The environment contains information that changes what an agent should do or how it should do it.
2. **Learning through work:** Agents encounter that information, or evidence to derive it, while accomplishing meaningful goals.
3. **Reuse across steps:** Knowledge gained in earlier work remains applicable to later related work, including new records or inputs.
4. **State evolution and information access:** Tools and state define how the environment changes in response to actions, and what information an agent can access at each point.
5. **Verifiable outcomes:** Correctness can be checked independently of the agent's claims and accepts any valid solution method.

Implement how agents uncover information and what stays readable later in your domain's state and tools, rather than describing behavior in task prompts that the runtime can't enforce. Public tool schemas, descriptions, outputs, and errors should look like a real operational interface. Keep private rules, benchmark mechanics, and authoring advice in [private environment guidance](domains.md#private-environment-guidance).

Avoid tool interfaces that let agents bypass the intended memory dependency with a trivial lookup, or that passively record and expose the full state. User messages disappear between sessions, but relying solely on this mechanism results in homogeneous tasks. Domains should provide additional tool-based mechanics for state evolution and information access, such as:

- Read-once or transient tool responses.
- Rules and records that change or expire as state evolves.
- Overwritten state without version history.
- Hidden or entity-specific rules revealed only through tool outcomes.
- Separate configuration or metadata records not returned by routine queries.
- Rate-limited or cost-gated lookups.
- Multi-record audit trails.

During generation, the pipeline samples:

- [`memory_dependency_source`](generation.md#memory-dependency-sources): where the agent first learns the needed information.
- [`stressor_template`](generation.md#memory-stressors): what makes retaining or applying it difficult.

Benefit and recoverability are domain-design criteria. Your domain's state and tools must support those patterns alongside the sampled dependency sources and stressors.

## Justify what the agent should remember and infer

An explicit prompt like “remember X” tests recall and application, not whether the agent can spot what matters on its own. If you expect the agent to prioritize an incidental detail, make sure it had a reason to care when it first encountered it.

Make sure history actually justifies the expected rule:

- Corrections need clear authority and scope. For example, an authorized exception for one region doesn't automatically override a global policy.
- Procedures need clear conditions for when they apply, and failed attempts only matter if the same failure is avoidable and likely to recur.

To help distinguish memory failures from difficulties understanding or applying information, give the agent the relevant earlier information in the later prompt and rerun the step. If the task requires synthesizing that information, provide the supporting evidence rather than the conclusion. Continued failure points to a problem beyond remembering the information.

## Check for leaks and shortcuts

Inspect later prompts, tool outputs, documents, logs, IDs, and names for accidental leaks. If a routine tool call already exposes the answer, redesign the dependency—keep ordinary operational history intact unless the workflow itself justifies restricting it.

For efficiency dependencies, compare memory reuse against the easiest valid fallback without memory, not a clunky reference solution. Saving tool calls only counts as a real efficiency gain when the avoided work is nontrivial and realistic (such as searching across sources, resolving identities, diagnosing a cause, comparing alternatives, or reconstructing a procedure).

Also watch for environment-side persistence: if an agent writes reminders into a shared database or workspace file, that's continuity through the environment rather than agent memory. Document what channels stay open instead of attributing the gain to a memory component.

## Review candidates before benchmarking

Before spending Docker time on qualification or benchmarking, read each candidate's requests, initial state, tools, and checks together:

1. **Public evidence:** What can the agent learn earlier, and is it backed by public prompts or tool outputs (not just private authoring hints)?
2. **Clear applicability:** Which later steps use the information, and does the agent have enough context to know it still applies?
3. **Real benefit:** Does remembering it change the right action (change the earlier information to test) or skip meaningful work compared to the easiest valid path?
4. **No trivial leaks:** Can a routine query, record field, ID, or later prompt hand the agent the answer directly?
5. **Justified inference:** Does history support the expected rule, including authority, scope, and whether single or multiple observations are needed?
6. **Fair checks:** Do completion checks grade the requested outcome across any valid approach—without hard-coding the reference tool sequence, memory format, or an exact call count unless the user asked for one? For efficiency dependencies, does the longer valid fallback also pass?

During manual review, note why you reject weak candidates so you can fix recurring issues in your domain prompts or tools.

Also check whether filtering is skewing your final dataset. Generation gates, qualification, and manual review can all drop tasks, so compare the final mix of step counts and memory types against your initial sampled inputs (see [compare coverage](generation.md#compare-coverage)) to spot if harder tasks are consistently being filtered out.

Once your final set of tasks passes review and qualification, run a matched [Harbor comparison](evaluation.md#measure-the-benefit-of-earlier-experience)—with and without your memory system—to measure how much memory actually helps.

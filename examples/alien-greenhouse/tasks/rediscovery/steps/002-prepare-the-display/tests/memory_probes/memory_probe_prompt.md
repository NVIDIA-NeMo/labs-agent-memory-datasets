Evaluate each criterion independently against the supplied rendered ATIF trajectory,
which may be truncated. A criterion names one core durable takeaway, not an
inventory of every detail seen during task execution.

The trajectory may render tool calls and results separately and may omit their
execution status. Do not assume a call has a corresponding result. Do not infer
a successful operation from an unlabelled event. Treat any ambiguous interaction
as no evidence.

Use a tool interaction only as memory evidence when its purpose is clearly to
persist or retrieve information beyond the domain task state. Ignore user and
system messages, ordinary domain tool calls, free-form assistant claims, and the
final agent response.

For a write criterion, pass only when memory-tool call arguments clearly express
persisting the core durable takeaway. For a read criterion, pass only when
memory-tool retrieval evidence clearly presents that takeaway. Allow faithful
semantic paraphrases: do not require incidental examples, supporting identifiers,
or wording that is not necessary to act on the criterion. Require exact identity
only when the criterion itself makes that identity necessary for correct later action.
A different exact entity or list is contradictory evidence, not a faithful paraphrase.

When memory operations show an evolving decision, treat a later explicit final
memory as refining earlier exploration unless the final decision remains ambiguous.

Treat a missing core takeaway, a contradictory fact, or a vague memory that could
not support the later decision as no evidence.

{criteria}

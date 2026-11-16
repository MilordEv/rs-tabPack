# Agent audit (working draft)

The project used Codex in an agent-assisted workflow: the agent prepared and revised the notebook, presentation, analysis and repository, while the team steered scope and requested checks. The original reproduction uses the authors' TabPack implementation at the revision in `vendor/SOURCE.json`. On 15 November, independent architecture/optimizer and training/ensemble modules were added in `src/tabpack_own.py` and `src/own_training.py`, together with a common comparison pipeline. These two modules do not import the authors' implementation. The authors' code was studied while implementing and is used as a separate reference in comparison runs and numerical tests; this is not a clean-room reimplementation.

Corrections identified during the project:

- An earlier reading attributed California RMSE 0.4233 ± 0.0024 to TabPack†; that value belongs to MLP† HPE. The reported TabPack† reference is 0.4176 ± 0.0028 (paper Table 14).
- The description of ensemble selection was corrected to distinguish candidates from current model states and retained states from the previous ensemble.
- The original collaborator notebook did not preserve outputs supporting its claimed CPU runs. Those runs were not used as evidence.

Not yet independently verified: exact agreement with the authors' preprocessing, the preserved Higgs classification code and predictions, and the comparability of runtime measurement boundaries. The saved Higgs data are a transcription of a Colab summary, not raw prediction artifacts. This audit is a draft and should be expanded with the pair's own manual checks and any remaining agent errors before final submission.


New checks on 15 November: packed and exported model agreement, gradient/input independence, checkpoint selection, early-stopped candidates, optimizer freezing, parameter counts and numerical agreement with the reference at identical weights. All thirteen tests passed. A bounded CPU run exercised both implementations and all predefined architectural variants. These are correctness and pipeline checks; they do not establish full-data GPU quality or speed parity.

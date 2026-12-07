from ...settings_schema.python.workflow import Workflow
from ...settings_schema.python.workflow import WorkflowTree


def get_workflow_tree(
    pulseNo: int,
    workflow: Workflow | None,
    tree_name: str,
    settings_file_name: str,
    data_description: str,
) -> tuple[WorkflowTree, int]:
    """
    Select one MDSplus tree from the `workflow.xml` which an IDS's settings file links to, and the pulse to read it from.

    :param pulseNo: Pulse number being reconstructed
    :param workflow: The `workflow` of the IDS's settings, e.g. `MagneticsSettings.workflow`, which is `None` when the settings file links to none
    :param tree_name: The MDSplus tree to select, e.g. "SPIDER"
    :param settings_file_name: The IDS's settings file, e.g. "magnetics.xml", for the error message
    :param data_description: What is read from the tree, e.g. "the poloidal field probes' measurements", for the error message
    :return: The tree's settings, and the pulse to read it from: its `pulseNo`, or the pulse being reconstructed when its `pulseNo` is nil
    """

    # The trees' names are compared, rather than `tree_name in workflow.tree`, which mypy's `strict_equality` takes as comparing a `str` with a
    # `WorkflowTree`
    tree_names: list[str] = []
    if workflow is not None:
        for workflow_tree_listed in workflow.tree:
            tree_names.append(workflow_tree_listed.tree_name)
    if workflow is None or tree_name not in tree_names:
        raise ValueError(
            f"`{settings_file_name}` must link to a `workflow.xml` holding the {tree_name} `tree`, which says which {tree_name} run to read "
            f"{data_description} from"
        )
    workflow_tree: WorkflowTree = workflow.tree[tree_name]

    # A nil `pulseNo` reads the pulse being reconstructed
    if workflow_tree.pulseNo is None:
        tree_pulseNo: int = pulseNo
    else:
        tree_pulseNo = workflow_tree.pulseNo

    return workflow_tree, tree_pulseNo

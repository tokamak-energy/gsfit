# Note, this example will only run inside Tokamak Energy's network

from gsfit import Gsfit
from gsfit.settings_schema.python.equilibrium.timeslices import Timeslices
from gsfit.settings_schema.python.workflow import Workflow

# pulseNo = 13662
# 12739 = no ELMAG ??
# 12738 = no DIALOOP ??
for pulseNo in [11842]:
    # pulseNo = 13542 # type-I ELMs 94 -> 112ms !!!
    pulseNo_write = pulseNo + 11_000_000  # Write to a "million" modelling pulse number

    # Construct the GSFit object
    gsfit_controller: Gsfit = Gsfit(
        pulseNo=pulseNo,
        run_name="RUN04",
        run_description="Same as RUN03, more equilibrium post-processing",
        # run_description="Same as RUN04, higher time resolution",
        # run_description="Same as RUN04, on magnetics time scale",
        write_to_mds=True,
        settings_path="st40_P2p3_calibrations",
        pulseNo_write=pulseNo_write,
    )
    timeslices_settings: Timeslices = gsfit_controller.settings_xml.ids.equilibrium.timeslices
    # timeslices_settings.method = "user_defined"
    # timeslices_settings.user_defined = [143.0e-3]  # [second]

    # timeslices_settings.arange.time_start = 20.0e-03  # [second]
    # timeslices_settings.arange.time_end = 230.0e-03  # [second]
    # timeslices_settings.arange.dt = 0.05e-03  # [second]

    # timeslices_settings.arange.time_start = 94.0e-03  # [second]
    # timeslices_settings.arange.time_end = 112.0e-03  # [second]
    # timeslices_settings.arange.dt = 0.01e-03  # [second]

    # Read the magnetic signals from before the digital filter, which MAG#BEST holds
    gsfit_controller.settings_xml.database_reader.method = "st40_mdsplus"
    # Every IDS's settings link to the same `workflow.xml`, so changing a tree's run here changes it for all of them
    workflow: Workflow | None = gsfit_controller.settings_xml.ids.magnetics.workflow
    assert workflow is not None
    workflow.tree["MAG"].run_name = "BEST"
    workflow.tree["PSU2COIL"].run_name = "RUN02"

    # Run
    gsfit_controller.run()

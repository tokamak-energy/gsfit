from gsfit import Gsfit

pulseNo = 13343  # sed_tag:pulse_num_replay
pulseNo_write = 99_000_230
run_name = "RUN01"  # sed_tag:run_name_replay

# Construct the GSFit object; using the "st40_setup_for_rtgsfit" settings.
# Its `database_writer.xml` selects the `rtgsfit_mdsplus` writer, which writes into the RTGSFIT MDSplus tree, and the signals RTGSFit reads its
# coil currents from, PRESHOT:COIL_SIGNALS and PRESHOT:COIL_MATRIX, are in `rtgsfit_code_settings.xml`
gsfit_controller = Gsfit(
    pulseNo=pulseNo,
    run_name=run_name,
    run_description="Using a single degree of freedom for p_prime and ff_prime; and 15 eigenmodes for the IVC",
    write_to_mds=True,
    pulseNo_write=pulseNo_write,
    settings_path="st40_setup_for_rtgsfit",
)

# Run
gsfit_controller.run()

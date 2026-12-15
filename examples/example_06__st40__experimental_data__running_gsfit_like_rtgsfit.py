# Note, this example will only run inside Tokamak Energy's network
#
# Example 06: run GSFit with the same settings as RTGSFit, `st40_setup_for_rtgsfit`, and write GSFit's own results

from gsfit import Gsfit

pulseNo = 13343
pulseNo_write = pulseNo + 11_000_000

gsfit_controller: Gsfit = Gsfit(
    pulseNo=pulseNo,
    run_name="LIKE_RTGS",
    run_description="Using a single degree of freedom for p_prime and ff_prime; and 5 eigenmodes for the IVC",
    write_to_mds=True,
    pulseNo_write=pulseNo_write,
    settings_path="st40_setup_for_rtgsfit",
)

# Reconstruct the `arange` times in `st40_setup_for_rtgsfit`'s `equilibrium/timeslices.xml`
gsfit_controller.settings_xml.ids.equilibrium.timeslices.method = "arange"
# Write GSFit's own results
gsfit_controller.settings_xml.database_writer.method = ["tokamak_energy_mdsplus_new"]

gsfit_controller.run()

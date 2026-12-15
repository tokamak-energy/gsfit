# Note, this example will only run inside Tokamak Energy's network

from gsfit import Gsfit
from gsfit.settings_schema.python.equilibrium.constraints_diamagnetic_flux import DiamagneticFlux

pulseNo = 14_681  # A real experimental shot
pulseNo_write = pulseNo + 52_000_000  # Write to a "million" modelling pulse number

# Construct the GSFit object
gsfit_controller: Gsfit = Gsfit(
    pulseNo=pulseNo,
    run_name="ITER08",
    run_description="Testing multiply the sqrt by sign(f_vac)",
    write_to_mds=True,
    pulseNo_write=pulseNo_write,
)

# Fit the diamagnetic flux, from the diamagnetic loop (DIALOOP)
diamagnetic_flux: DiamagneticFlux | None = gsfit_controller.settings_xml.ids.equilibrium.constraints.diamagnetic_flux
assert diamagnetic_flux is not None
diamagnetic_flux.weight = 1e2
diamagnetic_flux.include = True
# Need to lower time_end from 250ms to 249ms since DIALOOP doesn't have data at 250ms
gsfit_controller.settings_xml.ids.equilibrium.timeslices.arange.time_end = 249.0e-3  # [second]

# Run
gsfit_controller.run()

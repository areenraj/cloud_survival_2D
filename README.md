# Cloud Survival in Galactic Halo

This project is a reproduction and expansion of the original case setup outlined in - https://doi.org/10.1093/mnras/stag1405. We have successfully reproduced the original 3D setup in AGILE and included a 2D translation of the simulation. Currently, only the adiabatic case is supported.

### Usage
To prescribe the background profiles for the case, we have made the use of lookup tables defined in the `mod_background` files. These must be included while building AMRVAC and, hence, custom makefiles that do so have been provided - please make use of them.

For AGILE, please replace this line in your `make/30-fypp.mk`
```
source_files := $(shell find $(agile)/src -name '*.fpp') mod_usr.fpp $(usr_sources)
```

The current resolution for the lookup table is 50000 points for gravity, pressure and density. The pressure is integrated upward from a fixed mid-plane value `p_mid` = $4.1 \times 10^{-12} \mathrm{dyn/cm}^2$ - this has been confirmed by the authors as the pressure normalization they choose for the simulation.

While running the simulation please adjust the maximum number of blocks based on your compute. 

## Explanation of the refinement routine

We make use of the native tracer support in AMRVAC that advects a scalar field along with the solving for the other variables. This is later used to track cloud particles and actively used to perform refinement during the simulation.

In the `usr_amr_refine` subroutine, we first identify whether the block contains cloud material exceeding a certain threshold value of the tracer. The second check also identifies whether enough density of the cloud material is present to prevent unnecessary over-refinement of every block containing the tracer. 

These threshold values are as follows
1. `C_min` - Currently this is taken as `1d-3` as testing with even finer options gives the same result.
2. `rho_bulk` - Identifies the bulk of the cloud material to refine - currently at $0.01$ times the original cloud density. Can. be tested with coarser values such as $0.1$ which give the same results

```
subroutine usr_amr_refine(igrid, level, ixI^L, ixO^L, qt, w, x, &
                            refine, coarsen)
    .
    .
    .

    has_tracer = any(w(ixO^S, tracer(1)) > C_min * w(ixO^S, rho_))
    has_bulk   = any(w(ixO^S, tracer(1)) > C_min * w(ixO^S, rho_) .and. &
                     w(ixO^S, rho_)      > rho_cl_bulk)

    if (has_bulk) then
       refine  = 1                           ! bulk cloud: force refinement
       coarsen = 0
    else if (has_tracer) then
       refine = -1                           ! diluted remnant: stop refining it
       if (level > level_bg) coarsen = 1     ! and release the cells
    end if
    ! no tracer at all -> refine = coarsen = 0 -> Lohner decides, untouched
  end subroutine usr_amr_refine
```

Since, the background can also be sensitive to refinement, we have defined an upper threshold to not refine it beyond that. Currently this is at $2$ but testing has showed that increasing it does not change the results.

## Thermal Conduction and Radiative Cooling
Since the underlying paper only applies RC and TC to the cloud, we have introduced masking in the radiaitive cooling and the thermal conduction modules. This mask is cell-based for radiative cooling and face-based for thermal conduction.
1. Cell-based - Checks whether the selected cell has cloud material above a certain concentration or not.
2. Face-based - Checks whether the selected face is between two cloud cells or not. This prevent conduction between a cloud cell and a background cell or between background cells. 

We have also added a slope limiter for the thermal conduction temperature gradient - which is lifted from the one implemented in the MHD module. The limiter takes the calculated gradient from the corner values and clamps it withing the range of `[g*alpha, g/alpha]` - where `g` is the gradient at the flux faces and `alpha` is a limiter coefficient that 0.85 for 2D and 0.75 for 3D. This ensures that heat flows in the right direction - from a cold cell to a hotter one.

We have also added related expressions for the conductivity and the saturated heat flux that is lifted from the paper. 

Conductivity (Spitzer, reduced by $f_\mathrm{sup}$), zero outside the cloud tracer:

$$
\kappa(T) =
\begin{cases}
\kappa_0\,T^{5/2}, & C \ge C_\mathrm{min} \\
0, & C < C_\mathrm{min}
\end{cases}
\qquad
\kappa_0 = f_\mathrm{sup}\,\frac{1.84\times10^{-5}}{\ln\Lambda}
\ \mathrm{erg\,s^{-1}\,cm^{-1}\,K^{-7/2}}
$$

with $f_\mathrm{sup} = 0.1$ and $\ln\Lambda = 35$, so $\kappa_0 = 5.2571\times10^{-8}$ (`tc_kappa0`).
$C = \rho_\mathrm{tr}/\rho$ is the cloud tracer concentration and $C_\mathrm{min} = 10^{-6}$ (`tc_mask_Cmin`).

Saturated heat flux

$$
q_\mathrm{sat} = 5\,\phi_\mathrm{sat}\,\rho\,c^3,
\qquad c^2 = \frac{p}{\rho},
\qquad \phi_\mathrm{sat} = \sqrt{f_\mathrm{sup}} = 0.316228
$$

($\phi_\mathrm{sat}$ is `tc_phi_sat`). At a face $i+\tfrac12$, $q_\mathrm{sat}$ uses the density and sound speed of the hotter of the two cells, and the conductive flux is capped at it:

$$
q_{\mathrm{sat},\,i+1/2} = 5\,\phi_\mathrm{sat}\,\rho_h\,c_h^3,
\qquad h = \operatorname*{arg\,max}_{k\in\{i,\,i+1\}} T_k
$$

$$
q_{i+1/2} = \operatorname{sign}\!\left(q_{i+1/2}\right)\,
\min\!\left(\left|q_{i+1/2}\right|,\ q_{\mathrm{sat},\,i+1/2}\right),
\qquad q = -\kappa\,\nabla T
$$


This is supplemented with the SD93 cooling table that the paper uses.
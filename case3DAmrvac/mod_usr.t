module mod_usr
  use mod_global_parameters
  use mod_usr_methods
  use mod_hd
  use mod_background

  implicit none

  ! Cloud initial position, size and velocity in pc and km/s
  double precision, parameter :: cloud_x   = 0.0d0
  double precision, parameter :: cloud_y   = 0.0d0
  double precision, parameter :: cloud_z   = 5.0d3
  double precision, parameter :: cloud_r   = 1.0d2    
  double precision, parameter :: cloud_vz  = -1.0d2   
  double precision, parameter :: cloud_nH  = 0.162d0  ! cm^-3

  double precision :: rho_cl 
  double precision :: rho_cl_bulk                 ! refinement threshold density

  logical :: fix_bg_level = .false.               
  integer :: bg_level     = 1                     ! refinement level of background

contains

  subroutine usr_init()

    unit_length        = 3.0857d18   ! 1 pc
    unit_velocity      = 1.0d5       ! 1 km/s
    unit_numberdensity = 0.1d0       ! 0.1 cm^-3

    call usr_params_read(par_files)
    call bg_params_read(par_files)

    usr_set_parameters => usr_setup_background
    usr_init_one_grid  => usr_initial_conditions
    usr_gravity        => usr_gravity_field
    usr_refine_grid    => usr_amr_refine

    call hd_activate()

  end subroutine usr_init

  subroutine usr_setup_background
    double precision :: rho_bg, p_bg, g_bg
    call init_background()

    rho_cl      = mp_cgs * cloud_nH / unit_density
    rho_cl_bulk = 0.01d0 * rho_cl

    ! Cooling floor = maximum initial cloud temperature 
    if (hd_radiative_cooling) then
       call get_background(cloud_z - cloud_r, rho_bg, p_bg, g_bg)
       rc_fl%tlow = p_bg / rho_cl
       if (mype == 0) print *, 'Cooling floor T [K] = ', rc_fl%tlow * unit_temperature
    end if
  end subroutine usr_setup_background

  subroutine usr_params_read(files)
    character(len=*), intent(in) :: files(:)
    integer :: n

    namelist /usr_list/ fix_bg_level, bg_level

    do n = 1, size(files)
       open(unitpar, file=trim(files(n)), status="old")
       read(unitpar, usr_list, end=111)
111    close(unitpar)
    end do
  end subroutine usr_params_read

  subroutine usr_initial_conditions(ixI^L, ixO^L, w, x)
    integer, intent(in)             :: ixI^L, ixO^L
    double precision, intent(inout) :: w(ixI^S, nw)
    double precision, intent(in)    :: x(ixI^S, 1:ndim)

    double precision :: rho_bg, p_bg, g_bg     ! background 
    double precision :: rho_loc          ! cloud 
    double precision :: dist, xx, yy, zz
    integer          :: ix^D

    ! Get and allocate background
    {do ix^DB=ixOmin^DB,ixOmax^DB\}
       xx = x(ix^D, 1)     ! horizontal coordinate (code = pc)
       yy = x(ix^D, 2)     ! horizontal coordinate (code = pc)
       zz = x(ix^D, 3)     ! vertical coordinate   (code = pc)

       call get_background(zz, rho_bg, p_bg, g_bg)

       dist = dsqrt((xx - cloud_x)**2 + (yy - cloud_y)**2 + (zz - cloud_z)**2)

       ! Sharp boundary
       if (dist < cloud_r) then
          rho_loc = rho_cl
        else
          rho_loc = rho_bg
       end if

       w(ix^D, rho_)    = rho_loc
       w(ix^D, mom(1))  = 0.0d0
       w(ix^D, mom(2))  = 0.0d0
       w(ix^D, p_)      = p_bg                         ! pressure equilibrium

       if (dist < cloud_r) then
         w(ix^D, tracer(1)) = 1.0d0
         w(ix^D, mom(3))    = cloud_vz
       else
         w(ix^D, tracer(1)) = 0.d0                     ! C = 0
         w(ix^D, mom(3))    = 0.0d0
       end if

    {enddo\}

    call hd_to_conserved(ixI^L, ixO^L, w, x)

  end subroutine usr_initial_conditions


  ! Gravity source term

  subroutine usr_gravity_field(ixI^L, ixO^L, wCT, x, gravity_field)
    integer, intent(in)             :: ixI^L, ixO^L
    double precision, intent(in)    :: wCT(ixI^S, nw)
    double precision, intent(in)    :: x(ixI^S, 1:ndim)
    double precision, intent(out)   :: gravity_field(ixI^S, ndim)

    double precision :: rho_bg, p_bg, g_bg, zz
    integer          :: ix^D

    gravity_field(ixO^S, 1) = 0.0d0
    gravity_field(ixO^S, 2) = 0.0d0

    {do ix^DB=ixOmin^DB,ixOmax^DB\}
      zz = x(ix^D, 3)

      call get_background(zz, rho_bg, p_bg, g_bg)

      ! setting sign
      if (zz >= 0.0d0) then
        gravity_field(ix^D, 3) = -g_bg
      else
        gravity_field(ix^D, 3) =  g_bg
      end if
    {enddo\}

  end subroutine usr_gravity_field

  subroutine usr_amr_refine(igrid, level, ixI^L, ixO^L, qt, w, x, &
                            refine, coarsen)
    integer, intent(in)          :: igrid, level, ixI^L, ixO^L
    double precision, intent(in) :: qt, w(ixI^S, nw), x(ixI^S, 1:ndim)
    integer, intent(inout)       :: refine, coarsen

    double precision, parameter :: C_min = 1.0d-6
    logical                     :: has_bulk

    if (hd_n_tracer < 1) return

    if (qt <= 0.0d0 .and. any((x(ixO^S,1)-cloud_x)**2 + (x(ixO^S,2)-cloud_y)**2 &
         + (x(ixO^S,3)-cloud_z)**2 < (1.2d0*cloud_r)**2)) then
       refine = 1;  coarsen = -1
       return
    end if

    ! w is CONSERVED here, so tracer(1) holds rho*C
    has_bulk = any(w(ixO^S, tracer(1)) > C_min * w(ixO^S, rho_) .and. &
                   w(ixO^S, rho_)      > rho_cl_bulk)

    if (has_bulk) then
       refine = 1;  coarsen = -1
    else if (fix_bg_level) then
       ! background and diluted gas: Lohner decides, never above bg_level
       if (level > bg_level) then
          refine = -1; coarsen = 1
       else if (level == bg_level) then
          refine = -1
       end if
    end if
    ! fix_bg_level = .false. -> refine = coarsen = 0 -> Lohner decides
  end subroutine usr_amr_refine
end module mod_usr


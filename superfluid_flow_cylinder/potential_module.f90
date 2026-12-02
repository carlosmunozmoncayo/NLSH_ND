!> Repulsive potential of the cylinder (inclusion_type = 'potential').
!! Shared by src2.f90 (exact and sts integrators) and b4step2.f90 (sts
!! predictor).  aux(inclusion_idx) = 1 inside the cylinder, 0 outside.
module potential_module
    implicit none
contains
    pure function potential_fun(inside_inclusion)
        real(kind=8), intent(in) :: inside_inclusion
        real(kind=8) :: potential_fun
        if (inside_inclusion > 0.5d0) then
            potential_fun = -100.0d0  ! High potential inside repulsive region
        else
            potential_fun = 0.0d0     ! Zero potential outside
        end if
    end function potential_fun
end module potential_module

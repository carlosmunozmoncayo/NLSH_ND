!> Split trapezoidal Strang (sts) source treatment for NLSH
!! (srcintegrator = 'sts', the default).
!!
!! The source S = i diag(a, 1/tau, 1/tau), a = kappa |q0|^(p-1) + V, is
!! applied with the trapezoidal rule split around one hyperbolic step:
!!
!!   predictor (b4step2):
!!       q1 <- (1 + i dt/(2 tau)) q1,      q0 <- exp(i a dt/2) q0
!!   corrector (src2, source_split = 'godunov'):
!!       q1 <- q1 / (1 - i dt/(2 tau)),    q0 <- exp(i a dt/2) q0
!!
!! i.e. (I - dt S/2) q^{n+1} = W((I + dt S/2) q^n) for the stiff relaxation
!! and exact evolution of q0. 
module nlsh_sts_module
    implicit none
    private
    public :: nlsh_sts_predictor, nlsh_sts_corrector

contains

    subroutine nlsh_sts_predictor(mbc,mx,my,meqn,q,dt,vpot)
        use cparam_mod, only: tau, kappa, pnonlinear
        integer, intent(in) :: mbc,mx,my,meqn
        real(kind=8), intent(in) :: dt
        real(kind=8), intent(inout) :: q(meqn,1-mbc:mx+mbc,1-mbc:my+mbc)
        real(kind=8), intent(in), optional :: vpot(1-mbc:mx+mbc,1-mbc:my+mbc)
        integer :: i, j, m
        real(kind=8) :: a, c, s, z, w, hth

        hth = 0.5d0*dt/tau
        do j = 1-mbc, my+mbc
            do i = 1-mbc, mx+mbc
                a = nonlin(q(1,i,j), q(4,i,j), kappa, pnonlinear)
                if (present(vpot)) a = a + vpot(i,j)
                c = cos(0.5d0*a*dt);  s = sin(0.5d0*a*dt)
                z = q(1,i,j);  w = q(4,i,j)
                q(1,i,j) = c*z - s*w
                q(4,i,j) = s*z + c*w
                do m = 2, 3
                    z = q(m,i,j);  w = q(m+3,i,j)
                    q(m,i,j)   = z - hth*w
                    q(m+3,i,j) = w + hth*z
                end do
            end do
        end do
    end subroutine nlsh_sts_predictor

    pure function nlsh_sts_corrector(local_q,dt,v) result(qn)
        use cparam_mod, only: tau, kappa, pnonlinear
        real(kind=8), intent(in) :: local_q(6), dt, v
        real(kind=8) :: qn(6)
        real(kind=8) :: a, c, s, hth, den
        integer :: m
        ! q1 <- q1/(1 - i hth) = q1 (1 + i hth)/(1 + hth^2)
        hth = 0.5d0*dt/tau
        den = 1.d0/(1.d0 + hth*hth)
        do m = 2, 3
            qn(m)   = (local_q(m)   - hth*local_q(m+3))*den
            qn(m+3) = (local_q(m+3) + hth*local_q(m))*den
        end do
        a = nonlin(local_q(1), local_q(4), kappa, pnonlinear) + v
        c = cos(0.5d0*a*dt); s = sin(0.5d0*a*dt)
        qn(1) = c*local_q(1) - s*local_q(4)
        qn(4) = s*local_q(1) + c*local_q(4)
    end function nlsh_sts_corrector

    pure function nonlin(z0,w0,kappa,p) result(a)
        real(kind=8), intent(in) :: z0, w0, kappa, p
        real(kind=8) :: a
        if (p > 3.d0) then
            a = kappa*(z0**2 + w0**2)**((p-1.d0)/2.d0)
        else
            a = kappa*(z0**2 + w0**2)
        end if
    end function nonlin

end module nlsh_sts_module


logical function sts_reflux_component(ivar)
!> Used by upbnd.f: apply the AMR conservation fix-up (refluxing at
!! coarse-fine interfaces) to component ivar?  .true. (library behaviour)
!! unless srcintegrator == 'sts'.  With sts the fix-up is off: no component
!! of NLSH is conserved (q0 and q1 both carry a rotation source), and the
!! fix-up mixes O(dx/sqrt(tau)) fluctuations of differently predicted
!! levels, which spoils the accuracy when tau is small.
    use cparam_mod, only: srcintegrator
    implicit none
    integer, intent(in) :: ivar
    sts_reflux_component = (trim(srcintegrator) /= 'sts')
end function sts_reflux_component

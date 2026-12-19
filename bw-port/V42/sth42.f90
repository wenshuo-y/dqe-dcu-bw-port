! V42: wrap the Sternheimer kernel so that the device-side drhoscf accumulator
! (filled by batch9_run mode 1) is flushed back to the host after the loop.
subroutine sth42(first_iter, time_reversed, npert, lrdvpsi, iudvpsi, &
         thresh, dvscfins, all_conv, avg_iter, drhoout, dbecsum, dbecsum_nc, &
         exclude_hubbard)
  use kinds, only: DP
  use fft_base, only: dffts
  use noncollin_module, only: nspin_mag
  use uspp_param, only: nhm
  use ions_base, only: nat
  use lsda_mod, only: nspin
  use response_kernels, only: sternheimer_kernel
  implicit none
  logical, intent(in) :: first_iter, time_reversed
  logical, intent(in), optional :: exclude_hubbard
  integer, intent(in) :: npert, lrdvpsi, iudvpsi
  real(DP), intent(in) :: thresh
  logical, intent(out) :: all_conv
  real(DP), intent(out) :: avg_iter
  complex(DP), intent(inout) :: dvscfins(dffts%nnr, nspin_mag, npert)
  complex(DP), intent(inout) :: drhoout(dffts%nnr, nspin_mag, npert)
  complex(DP), intent(inout) :: dbecsum(nhm*(nhm+1)/2, nat, nspin_mag, npert)
  complex(DP), intent(inout), optional :: dbecsum_nc(nhm, nhm, nat, nspin, npert)
  interface
    subroutine flush42() bind(C,name='flush42')
    end subroutine
  end interface
  call sternheimer_kernel(first_iter, time_reversed, npert, lrdvpsi, iudvpsi, &
        thresh, dvscfins, all_conv, avg_iter, drhoout, dbecsum, dbecsum_nc, exclude_hubbard)
  call flush42()
end subroutine

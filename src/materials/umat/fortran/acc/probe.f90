! Run as a program of its own before anything else: is there a GPU, and does it compute?
program prisma_umat_probe
  use openacc
  implicit none
  integer, parameter :: n = 1000
  integer :: i, devices
  real(8) :: x(n), total
  devices = acc_get_num_devices(acc_device_nvidia)
#ifdef PRISMA_ACC_HOST
  devices = 1
#endif
  if (devices < 1) then
    print '(a)', 'no NVIDIA GPU'
    stop 1
  end if
  total = 0
!$acc parallel loop copyout(x) reduction(+:total)
  do i = 1, n
    x(i) = sqrt(dble(i)**2)
    total = total + x(i)
  end do
  if (abs(total - 500500) > 1d-6 .or. abs(x(n) - n) > 1d-9) then
    print '(a)', 'the GPU computes wrong results'
    stop 1
  end if
  print '(a)', 'ok'
end program prisma_umat_probe

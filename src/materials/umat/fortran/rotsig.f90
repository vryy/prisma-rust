! sprime = r s r^T for a stress (lstr = 1) or strain (lstr = 2).
subroutine rotsig(s, r, sprime, lstr, ndi, nshr)
  implicit none
  integer, intent(in) :: lstr, ndi, nshr
  real(8), intent(in) :: s(ndi + nshr), r(3, 3)
  real(8), intent(out) :: sprime(ndi + nshr)
  real(8) :: a(3, 3), b(3, 3)
  integer :: i, j, k, l
  call prisma_umat_tensor(s, a, lstr, ndi, nshr)
  do j = 1, 3
    do i = 1, 3
      b(i, j) = 0
      do l = 1, 3
        do k = 1, 3
          b(i, j) = b(i, j) + r(i, k) * a(k, l) * r(j, l)
        end do
      end do
    end do
  end do
  do i = 1, ndi
    sprime(i) = b(i, i)
  end do
  if (nshr >= 1) sprime(ndi + 1) = b(1, 2) * lstr
  if (nshr >= 2) sprime(ndi + 2) = b(1, 3) * lstr
  if (nshr >= 3) sprime(ndi + 3) = b(2, 3) * lstr
end subroutine rotsig

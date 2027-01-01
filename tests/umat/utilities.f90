! Free form. Checks the utility routines; STATEV(1) is the number of errors.
subroutine umat(stress, statev, ddsdde, sse, spd, scd, rpl, ddsddt, drplde, drpldt, stran, dstran, &
    time, dtime, temp, dtemp, predef, dpred, cmname, ndi, nshr, ntens, nstatv, props, nprops, &
    coords, drot, pnewdt, celent, dfgrd0, dfgrd1, noel, npt, layer, kspt, jstep, kinc)
  include 'aba_param.inc'
  character*80 cmname
  character*256 name
  dimension stress(ntens), statev(nstatv), ddsdde(ntens, ntens), ddsddt(ntens), drplde(ntens), &
    stran(ntens), dstran(ntens), time(2), predef(1), dpred(1), props(nprops), coords(3), &
    drot(3, 3), dfgrd0(3, 3), dfgrd1(3, 3), jstep(4)
  dimension s(6), ps(3), an(3, 3), r(3, 3), b(6), a(3, 3), x(3)
  errors = 0
  s = (/ 10d0, -4d0, 3d0, 2d0, -5d0, 1d0 /) ! 11, 22, 33, 12, 13, 23
  call sinv(s, p, q, 3, 3)
  if (abs(p - 3) > 1d-12) errors = errors + 1
  if (abs(q - sqrt(0.5d0*(14d0**2 + 7d0**2 + 7d0**2) + 3*(4 + 25 + 1))) > 1d-12) errors = errors + 1
  ! a x = p x with the tensor written out
  a = reshape((/ 10d0, 2d0, -5d0, 2d0, -4d0, 1d0, -5d0, 1d0, 3d0 /), (/ 3, 3 /))
  do lstr = 1, 2
    b = s
    b(4:6) = s(4:6)*lstr
    call sprind(b, ps, an, lstr, 3, 3)
    do i = 1, 3
      x = an(i, :)
      if (maxval(abs(matmul(a, x) - ps(i)*x)) > 1d-12) errors = errors + 1
      if (abs(sum(x**2) - 1) > 1d-12) errors = errors + 1
    end do
    call sprinc(b, x, lstr, 3, 3)
    if (maxval(abs(x - ps)) > 1d-12) errors = errors + 1
    ! a quarter turn about 3: 1 to 2, 2 to -1
    r = reshape((/ 0d0, 1d0, 0d0, -1d0, 0d0, 0d0, 0d0, 0d0, 1d0 /), (/ 3, 3 /))
    call rotsig(b, r, s, lstr, 3, 3)
    if (maxval(abs(s - (/ -4d0, 10d0, 3d0, -2d0*lstr, -1d0*lstr, -5d0*lstr /))) > 1d-12) errors = errors + 1
    s = (/ 10d0, -4d0, 3d0, 2d0, -5d0, 1d0 /)
  end do
  call getjobname(name, length)
  if (name(1:length) /= 'prisma') errors = errors + 1
  call getoutdir(name, length)
  if (length < 1) errors = errors + 1
  statev(1) = errors
  if (props(1) > 0) call stdb_abqerr(-3, 'element %I, value %R in %S', noel, props(1), 'UMAT    ')
  ddsdde = 0
  do i = 1, ntens
    ddsdde(i, i) = 1
  end do
  stress = stress + dstran
end subroutine umat

! Calls UMAT at n points on the device. Returns 0, or 1 if XIT was called.
function prisma_umat_batch(n, ndi, nshr, ntens, nstatv, nprops, nv, np, &
    stress, statev, ddsdde, energy, stran, dstran, time, dtime, name, props, &
    coords, rot, celent, noel, npt, jstep, kinc, pnewdt) bind(c)
  use iso_c_binding
  implicit none
  ! nv and np are nstatv and nprops, but at least 1
  integer(c_int), value :: n, ndi, nshr, ntens, nstatv, nprops, nv, np, kinc
  real(c_double) :: stress(6, n), statev(nv, n), ddsdde(ntens, ntens, n)
  real(c_double) :: energy(3, n), stran(6, n), dstran(6, n), time(2), props(np)
  ! rot has DROT, DFGRD0 and DFGRD1
  real(c_double) :: coords(3, n), rot(3, 3, 3, n), celent(n), pnewdt(n)
  real(c_double), value :: dtime
  character(kind=c_char) :: name(80)
  integer(c_int) :: noel(n), npt(n), jstep(4), prisma_umat_batch
  character(len=80) :: cmname
  integer :: halted
  integer :: i, j, k, kdi, kshr, ktens, kstatv, kprops, layer, kspt, kkinc, js(4)
  real(8) :: rpl, drpldt, dt, temp, dtemp, t(2), predef(1), dpred(1)
  real(8) :: ddsddt(6), drplde(6)
  external umat
!$acc routine(umat) seq
  do i = 1, 80
    cmname(i:i) = name(i)
  end do
  halted = 0
!$acc parallel loop gang vector reduction(max:halted) &
!$acc& copy(stress, statev, energy) copyout(ddsdde, pnewdt) &
!$acc& copyin(stran, dstran, time, props, coords, rot, celent) &
!$acc& copyin(noel, npt, jstep, cmname) &
!$acc& private(js, t, predef, dpred, ddsddt, drplde, j, k) &
!$acc& private(kdi, kshr, ktens, kstatv, kprops, layer, kspt, kkinc) &
!$acc& private(rpl, drpldt, dt, temp, dtemp)
  do i = 1, n
    ! each point has its own copy of what the subroutine could change
    do k = 1, ntens
      do j = 1, ntens
        ddsdde(j, k, i) = 0
      end do
    end do
    do j = 1, 6
      ddsddt(j) = 0
      drplde(j) = 0
    end do
    do j = 1, 4
      js(j) = jstep(j)
    end do
    t(1) = time(1)
    t(2) = time(2)
    dt = dtime
    rpl = 0
    drpldt = 0
    temp = 0
    dtemp = 0
    predef(1) = 0
    dpred(1) = 0
    kdi = ndi
    kshr = nshr
    ktens = ntens
    kstatv = nstatv
    kprops = nprops
    layer = 1
    kspt = 1
    kkinc = kinc
    pnewdt(i) = 1
    call umat(stress(1, i), statev(1, i), ddsdde(1, 1, i), energy(1, i), &
      energy(2, i), energy(3, i), rpl, ddsddt, drplde, drpldt, stran(1, i), &
      dstran(1, i), t, dt, temp, dtemp, predef, dpred, cmname, kdi, kshr, &
      ktens, kstatv, props, kprops, coords(1, i), rot(1, 1, 1, i), pnewdt(i), &
      celent(i), rot(1, 1, 2, i), rot(1, 1, 3, i), noel(i), npt(i), layer, &
      kspt, js, kkinc)
    ! the mark of prisma_xit
    if (rpl == 1.2345d300) halted = 1
  end do
  prisma_umat_batch = halted
end function prisma_umat_batch

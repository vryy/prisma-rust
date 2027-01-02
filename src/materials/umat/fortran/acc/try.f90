! Calls the library for the GPU once, in a process of its own, since an error there ends the
! process. Like the program it is not linked by nvfortran and loads the library at run time.
! Reads from input.txt: dimension, NSTATV, NPROPS, CMNAME and PROPS. The strain is tiny.
program prisma_umat_try
  use iso_c_binding
  implicit none
  integer(c_int), parameter :: n = 64
  interface
    function dlopen(file, mode) bind(c)
      import
      type(c_ptr) :: dlopen
      character(kind=c_char) :: file(*)
      integer(c_int), value :: mode
    end function dlopen
    function dlsym(library, name) bind(c)
      import
      type(c_funptr) :: dlsym
      type(c_ptr), value :: library
      character(kind=c_char) :: name(*)
    end function dlsym
  end interface
  abstract interface
    function batch_call(n, ndi, nshr, ntens, nstatv, nprops, nv, np, &
        stress, statev, ddsdde, energy, stran, dstran, time, dtime, name, props, &
        coords, rot, celent, noel, npt, jstep, kinc, pnewdt) bind(c)
      import
      integer(c_int), value :: n, ndi, nshr, ntens, nstatv, nprops, nv, np, kinc
      real(c_double), value :: dtime
      real(c_double) :: stress(*), statev(*), ddsdde(*), energy(*), stran(*)
      real(c_double) :: dstran(*), time(*), props(*), coords(*), rot(*), celent(*)
      real(c_double) :: pnewdt(*)
      character(kind=c_char) :: name(*)
      integer(c_int) :: noel(*), npt(*), jstep(*), batch_call
    end function batch_call
  end interface
  procedure(batch_call), pointer :: batch
  type(c_ptr) :: library
  type(c_funptr) :: address
  integer(c_int) :: dim, nstatv, nprops, nshr, ntens, code, noel(n), npt(n)
  integer(c_int) :: jstep(4)
  integer :: i, j
  character(len=80) :: cmname
  real(c_double) :: time(2)
  real(c_double), allocatable :: props(:), statev(:, :), ddsdde(:, :, :)
  real(c_double) :: stress(6, n), energy(3, n), stran(6, n), dstran(6, n)
  real(c_double) :: coords(3, n), rot(3, 3, 3, n), celent(n), pnewdt(n)
  open (10, file='input.txt', status='old')
  read (10, *) dim, nstatv, nprops
  read (10, '(a)') cmname
  allocate (props(max(1, nprops)), statev(max(1, nstatv), n))
  props = 0
  do i = 1, nprops
    read (10, *) props(i)
  end do
  close (10)
  nshr = 3
  if (dim == 2) nshr = 1
  ntens = 3 + nshr
  allocate (ddsdde(ntens, ntens, n))
  ! RTLD_NOW
  library = dlopen('./umat_gpu.so' // c_null_char, 2_c_int)
  if (.not. c_associated(library)) stop 'the library does not load'
  address = dlsym(library, 'prisma_umat_batch' // c_null_char)
  if (.not. c_associated(address)) stop 'the library has no prisma_umat_batch'
  call c_f_procpointer(address, batch)
  stress = 0
  statev = 0
  ddsdde = 0
  energy = 0
  stran = 0
  coords = 0
  rot = 0
  time = 0
  celent = 1
  pnewdt = 1
  jstep = [1, 1, 0, 0]
  do i = 1, n
    noel(i) = i
    npt(i) = 1
    do j = 1, 3
      rot(j, j, :, i) = 1
    end do
    do j = 1, 6
      dstran(j, i) = 1d-9 * mod(7 * i + 3 * j, 11)
    end do
    do j = 1, 3
      rot(j, j, 3, i) = 1 + dstran(j, i)
    end do
  end do
  code = batch(n, 3_c_int, nshr, ntens, nstatv, nprops, max(1, nstatv), max(1, nprops), &
    stress, statev, ddsdde, energy, stran, dstran, time, 1d0, cmname, props, &
    coords, rot, celent, noel, npt, jstep, 1_c_int, pnewdt)
  if (code /= 0 .and. code /= 1) stop 'the library returns nonsense'
  print '(a)', 'ok'
end program prisma_umat_try

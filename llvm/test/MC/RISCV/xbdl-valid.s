# RUN: llvm-mc -triple=riscv64 -mcpu=bdl-v1-mini -show-encoding %s \
# RUN:   | FileCheck -check-prefixes=CHECK-ASM,CHECK-ENC %s
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mcpu=bdl-v1-mini %s \
# RUN:   | llvm-objdump --mcpu=bdl-v1-mini -d --no-show-raw-insn --no-print-imm-hex - \
# RUN:   | FileCheck -check-prefix=CHECK-DIS %s

# D1: 5D DMA (0x0B, f3=000)
# CHECK-ASM: bdl.dmac.csrw 0, t0
# CHECK-ENC: encoding: [0x0b,0x80,0x02,0x00]
# CHECK-DIS: bdl.dmac.csrw 0, t0
bdl.dmac.csrw 0, t0

# CHECK-ASM: bdl.dmac.csrr t1, 18
# CHECK-ENC: encoding: [0x0b,0x03,0x20,0x05]
# CHECK-DIS: bdl.dmac.csrr t1, 18
bdl.dmac.csrr t1, 18

# CHECK-ASM: bdl.dmac.csrc 18, t0
# CHECK-ENC: encoding: [0x0b,0x80,0x22,0x09]
# CHECK-DIS: bdl.dmac.csrc 18, t0
bdl.dmac.csrc 18, t0

# CHECK-ASM: bdl.dma.launch a0
# CHECK-ENC: encoding: [0x0b,0x00,0xb5,0x0c]
# CHECK-DIS: bdl.dma.launch a0
bdl.dma.launch a0

# CHECK-ASM: bdl.dma.g.commit 3
# CHECK-ENC: encoding: [0x0b,0x00,0x30,0x10]
# CHECK-DIS: bdl.dma.g.commit 3
bdl.dma.g.commit 3

# CHECK-ASM: bdl.dma.g.wait a1, 3
# CHECK-ENC: encoding: [0x8b,0x05,0x30,0x14]
# CHECK-DIS: bdl.dma.g.wait a1, 3
bdl.dma.g.wait a1, 3

# CHECK-ASM: bdl.dma.event.arrive 7
# CHECK-ENC: encoding: [0x0b,0x00,0x70,0x18]
# CHECK-DIS: bdl.dma.event.arrive 7
bdl.dma.event.arrive 7

# CHECK-ASM: bdl.dma.event.inquire a2, 7
# CHECK-ENC: encoding: [0x0b,0x06,0x70,0x1c]
# CHECK-DIS: bdl.dma.event.inquire a2, 7
bdl.dma.event.inquire a2, 7

# CHECK-ASM: bdl.dma.event.wait 7, t2
# CHECK-ENC: encoding: [0x0b,0x80,0x73,0x20]
# CHECK-DIS: bdl.dma.event.wait 7, t2
bdl.dma.event.wait 7, t2

# CHECK-ASM: bdl.dma.event.clear 7
# CHECK-ENC: encoding: [0x0b,0x00,0x70,0x24]
# CHECK-DIS: bdl.dma.event.clear 7
bdl.dma.event.clear 7

# D2-D4: Hardware Event (0x0B, f3=001/010/011)
# CHECK-ASM: bdl.event.ctrl0.w 5, t0
# CHECK-ENC: encoding: [0x0b,0x90,0x02,0x05]
# CHECK-DIS: bdl.event.ctrl0.w 5, t0
bdl.event.ctrl0.w 5, t0

# CHECK-ASM: bdl.event.count.r a0, 5
# CHECK-ENC: encoding: [0x0b,0x15,0x80,0x05]
# CHECK-DIS: bdl.event.count.r a0, 5
bdl.event.count.r a0, 5

# CHECK-ASM: bdl.v.inquire zero, 9
# CHECK-ENC: encoding: [0x0b,0x20,0x90,0x00]
# CHECK-DIS: bdl.v.inquire zero, 9
bdl.v.inquire zero, 9

# CHECK-ASM: bdl.v.arrive 9
# CHECK-ENC: encoding: [0x0b,0x20,0x90,0x04]
# CHECK-DIS: bdl.v.arrive 9
bdl.v.arrive 9

# CHECK-ASM: bdl.v.wfe 9, t0
# CHECK-ENC: encoding: [0x0b,0xa0,0x92,0x08]
# CHECK-DIS: bdl.v.wfe 9, t0
bdl.v.wfe 9, t0

# CHECK-ASM: bdl.v.clear 9, t1
# CHECK-ENC: encoding: [0x0b,0x20,0x93,0x0c]
# CHECK-DIS: bdl.v.clear 9, t1
bdl.v.clear 9, t1

# CHECK-ASM: bdl.m.inquire 9
# CHECK-ENC: encoding: [0x0b,0x30,0x40,0x02]
# CHECK-DIS: bdl.m.inquire 9
bdl.m.inquire 9

# CHECK-ASM: bdl.m.arrive 9
# CHECK-ENC: encoding: [0x0b,0x30,0x50,0x02]
# CHECK-DIS: bdl.m.arrive 9
bdl.m.arrive 9

# CHECK-ASM: bdl.m.wfe 9, t0
# CHECK-ENC: encoding: [0x0b,0xb0,0x62,0x02]
# CHECK-DIS: bdl.m.wfe 9, t0
bdl.m.wfe 9, t0

# CHECK-ASM: bdl.m.clear 9
# CHECK-ENC: encoding: [0x0b,0x30,0x70,0x02]
# CHECK-DIS: bdl.m.clear 9
bdl.m.clear 9

# D5: Ztt V0.7 Matrix ISA (0x2B, f3=000)
# CHECK-ASM: bdl.msettilem a0, a1
# CHECK-DIS: bdl.msettilem a0, a1
bdl.msettilem a0, a1

# CHECK-ASM: bdl.msettilek a0, a1
# CHECK-DIS: bdl.msettilek a0, a1
bdl.msettilek a0, a1

# CHECK-ASM: bdl.msettilen a0, a1
# CHECK-DIS: bdl.msettilen a0, a1
bdl.msettilen a0, a1

# CHECK-ASM: bdl.msetgroupmodei 2
# CHECK-DIS: bdl.msetgroupmodei 2
bdl.msetgroupmodei 2

# CHECK-ASM: bdl.msettyp 3, t0
# CHECK-DIS: bdl.msettyp 3, t0
bdl.msettyp 3, t0

# CHECK-ASM: bdl.asettyp 2, t0
# CHECK-DIS: bdl.asettyp 2, t0
bdl.asettyp 2, t0

# CHECK-ASM: bdl.mconv.ew 2, 1
# CHECK-DIS: bdl.mconv.ew 2, 1
bdl.mconv.ew 2, 1

# CHECK-ASM: bdl.mmul.2d 0, 1, 2
# CHECK-DIS: bdl.mmul.2d 0, 1, 2
bdl.mmul.2d 0, 1, 2

# CHECK-ASM: bdl.mmulacc.2d 3, 4, 5
# CHECK-DIS: bdl.mmulacc.2d 3, 4, 5
bdl.mmulacc.2d 3, 4, 5

# CHECK-ASM: bdl.mmulsp.2d 0, 1, 2
# CHECK-DIS: bdl.mmulsp.2d 0, 1, 2
bdl.mmulsp.2d 0, 1, 2

# CHECK-ASM: bdl.mmulspacc.2d 0, 1, 2
# CHECK-DIS: bdl.mmulspacc.2d 0, 1, 2
bdl.mmulspacc.2d 0, 1, 2

# CHECK-ASM: bdl.mls.st 0, (a0), a1
# CHECK-DIS: bdl.mls.st 0, (a0), a1
bdl.mls.st 0, (a0), a1

# CHECK-ASM: bdl.mss.st 8, (a0), a1
# CHECK-DIS: bdl.mss.st 8, (a0), a1
bdl.mss.st 8, (a0), a1

# CHECK-ASM: bdl.mss.tst 9, (a0), a1
# CHECK-DIS: bdl.mss.tst 9, (a0), a1
bdl.mss.tst 9, (a0), a1

# CHECK-ASM: bdl.mlfactor.mx 16, (a0), a1
# CHECK-DIS: bdl.mlfactor.mx 16, (a0), a1
bdl.mlfactor.mx 16, (a0), a1

# CHECK-ASM: bdl.mlfactor.nv 1, (a0), a1
# CHECK-DIS: bdl.mlfactor.nv 1, (a0), a1
bdl.mlfactor.nv 1, (a0), a1

# CHECK-ASM: bdl.mlsparse 17, (a0), a1
# CHECK-DIS: bdl.mlsparse 17, (a0), a1
bdl.mlsparse 17, (a0), a1

# D6: RVV Custom-2 (0x5B)
# CHECK-ASM: bdl.vsetfpcfg 2
# CHECK-ENC: encoding: [0x5b,0x00,0x01,0x48]
# CHECK-DIS: bdl.vsetfpcfg 2
bdl.vsetfpcfg 2

# CHECK-ASM: bdl.vbcfg zero
# CHECK-DIS: bdl.vbcfg zero
bdl.vbcfg zero

# CHECK-ASM: bdl.vsfu.exp2.v v4, v2
# CHECK-DIS: bdl.vsfu.exp2.v v4, v2
bdl.vsfu.exp2.v v4, v2

# CHECK-ASM: bdl.vsfu.rcp.v v4, v2, v0.t
# CHECK-DIS: bdl.vsfu.rcp.v v4, v2, v0.t
bdl.vsfu.rcp.v v4, v2, v0.t

# CHECK-ASM: bdl.vcvt.fp8e4m3.v v4, v2
# CHECK-DIS: bdl.vcvt.fp8e4m3.v v4, v2
bdl.vcvt.fp8e4m3.v v4, v2

# CHECK-ASM: bdl.vcvt.fp8e5m2.v v4, v2, v0.t
# CHECK-DIS: bdl.vcvt.fp8e5m2.v v4, v2, v0.t
bdl.vcvt.fp8e5m2.v v4, v2, v0.t

# CHECK-ASM: bdl.vcvtm.scale.fp4.v v4, v2
# CHECK-DIS: bdl.vcvtm.scale.fp4.v v4, v2
bdl.vcvtm.scale.fp4.v v4, v2

# CHECK-ASM: bdl.vcvtm.scale.e4m3.v v4, v2
# CHECK-DIS: bdl.vcvtm.scale.e4m3.v v4, v2
bdl.vcvtm.scale.e4m3.v v4, v2

# CHECK-ASM: bdl.vcvtm.scale.e5m2.v v4, v2, v0.t
# CHECK-DIS: bdl.vcvtm.scale.e5m2.v v4, v2, v0.t
bdl.vcvtm.scale.e5m2.v v4, v2, v0.t

# CHECK-ASM: bdl.vcvtm.fp4.vv v4, v2, v6
# CHECK-DIS: bdl.vcvtm.fp4.vv v4, v2, v6
bdl.vcvtm.fp4.vv v4, v2, v6

# CHECK-ASM: bdl.vcvtm.fp8e4m3.vv v4, v2, v6
# CHECK-DIS: bdl.vcvtm.fp8e4m3.vv v4, v2, v6
bdl.vcvtm.fp8e4m3.vv v4, v2, v6

# CHECK-ASM: bdl.vcvtm.fp8e5m2.vv v4, v2, v6
# CHECK-DIS: bdl.vcvtm.fp8e5m2.vv v4, v2, v6
bdl.vcvtm.fp8e5m2.vv v4, v2, v6

# CHECK-ASM: bdl.vcvtn.fp4.vv v4, v2, v6, v0.t
# CHECK-DIS: bdl.vcvtn.fp4.vv v4, v2, v6, v0.t
bdl.vcvtn.fp4.vv v4, v2, v6, v0.t

# CHECK-ASM: bdl.vtredmv.v v4, v2
# CHECK-DIS: bdl.vtredmv.v v4, v2
bdl.vtredmv.v v4, v2

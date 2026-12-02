#ifndef TTRITON_CONVERSION_TRITONCPU_TO_LLVM_TARGETINFOCPU_H
#define TTRITON_CONVERSION_TRITONCPU_TO_LLVM_TARGETINFOCPU_H

#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"

namespace mlir::triton::cpu {

class TargetInfo : public mlir::triton::TargetInfoBase {
public:
  static constexpr int CacheLineSizeBytes = 64;

  TargetInfo() {}

  bool supportMaximumMinimum() const override {
    // TODO
    return true;
  }

  Value getClusterCTAId(RewriterBase &rewriter, Location loc) const override;

  Value ballot(RewriterBase &rewriter, Location loc, Type type,
               Value cmp) const override;

  Value getGlobalTimer(RewriterBase &rewriter, Location loc) const override;

  StringRef getAtomicSyncScope(MemSyncScope scope) const override;

  // Emit a block level barrier
  void barrier(Location loc, RewriterBase &rewriter,
               triton::gpu::AddrSpace targets) const override;

  // Emit a cluster-level barrier (not supported on CPU)
  void clusterBarrier(Location loc, RewriterBase &rewriter,
                      Operation *sourceOp) const override;

  // Emit a block level barrier with lowest level memory operation visibility
  void warpSync(Location loc, RewriterBase &rewriter) const override;

  void storeDShared(RewriterBase &rewriter, Location loc, Value ptr,
                    Value ctaId, Value val, Value pred) const override;
  Value loadDShared(RewriterBase &rewriter, Location loc, Value ptr,
                    Value ctaId, Type elemTy, Value pred,
                    Operation *localLoadOp = nullptr) const override;

  bool supportLdMatrix() const override { return false; }
  bool supportStMatrix() const override { return false; }

  Value shuffleXor(RewriterBase &rewriter, Location loc, Value val,
                   int i) const override;
  std::pair<Value, Value> shuffleUp(RewriterBase &rewriter, Location loc,
                                    Value val, int delta) const override;
  std::pair<Value, Value> shuffleDown(RewriterBase &rewriter, Location loc,
                                      Value val, int delta) const override;
  Value shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                   int i) const override;
  Value shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                   Value i) const override;

  Value permute(RewriterBase &rewriter, Location loc, Value a, Value b,
                Value selector) const override;

  Value programId(RewriterBase &rewriter, Location loc, ModuleOp moduleOp,
                  ProgramIDDim axis) const override;

  bool warpReduce(RewriterBase &rewriter, Location loc, SmallVector<Value> &acc,
                  triton::ReduceOp op, unsigned reduceLaneIdMask,
                  unsigned broadcastLaneIdMask) const override;

  Value loadRelaxed(RewriterBase &rewriter, Location loc, Value ptr,
                    Type valueTy, Value pred,
                    MemSyncScope scope) const override;
  void storeRelaxed(RewriterBase &rewriter, Location loc, Value ptr,
                    Value value, Value pred, MemSyncScope scope) const override;

  void printf(RewriterBase &rewriter, Value formatStrStart,
              int formatStrByteCount, ValueRange args,
              ArrayRef<bool> isSigned = {}) const override;

  void printf(RewriterBase &rewriter, StringRef msg, ValueRange args,
              ArrayRef<bool> isSigned = {}) const override;

  void assertFail(RewriterBase &rewriter, Location loc, StringRef message,
                  StringRef file, StringRef func, int line) const override;

  void assertTrap(RewriterBase &rewriter, Location loc) const override;

  int getSharedAddressSpace() const override;

  int getAddressSpace(Attribute addressSpace) const override;

  bool supportVectorizedAtomics() const override;
};

} // namespace mlir::triton::cpu

#endif

import { Vocab, Grammar, Module, TokenSet, Constraint, MaskStrategy, GLRMaskError, type ErrorKind } from '@glrmask/web';
import { init } from '@glrmask/web/manual';
async function example() {
  await init(new Uint8Array());
  using vocab = new Vocab([[0, new Uint8Array([97])]]);
  using grammar = Grammar.fromGlrm('extern token T start s nt s = T');
  using module = new Module(grammar);
  using tokens = new TokenSet([0]);
  using bound = module.bind('T', tokens);
  using constraint: Constraint = await bound.compile(vocab, { maskStrategy: MaskStrategy.FastMasks });
  using state = constraint.start();
  const mask: Uint32Array = state.mask();
  state.fillMask(mask);
  state.dispose();
  try { state.commitToken(0); } catch (error) {
    if (error instanceof GLRMaskError) {
      const kind: ErrorKind = error.kind;
      console.log(kind);
    }
  }
}
void example;

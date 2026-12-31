#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <spirv/unified1/spirv.h>
#include <spirv/unified1/GLSL.std.450.h>
#include "spirv_ir.h"

#define MAX_IDS 4096
#define MAX_PHIS 64
#define MAX_MEMBERS 256

/* what a SPIR-V id stands for */
typedef enum {
    K_NONE, K_VALUE, K_VARIABLE,            /* val: IR index */
    K_BUFFER,                               /* global variables; val: IR buffer */
    K_ID_VECTOR, K_LOCAL_INDEX,
    K_SHARED,                               /* a shared variable; val: its first dword */
    K_PTR,                                  /* val: IR index of the element */
    K_PTR_ID, K_LOADED_ID,                  /* val: IR_ID component (first one if loaded) */
    K_LABEL                                 /* val of a label: its word offset */
} kind;

typedef struct {
    kind k;
    int val;
    int is_const, binding, builtin;
    int slot;                               /* of K_PTR: the IR buffer */
    int pointee, scalar;                    /* types: pointed to, is a scalar */
    int block;                              /* of K_BUFFER: its struct type */
    int length;                             /* array types: element count, if of scalars */
    uint32_t literal;
} id_info;

typedef struct {
    const uint32_t *w;
    size_t n;
    id_info id[MAX_IDS];
    uint32_t bound;
    ir_program *p;
    int zero, depth, failed;
    char *error;
    size_t error_size;
    struct { uint32_t type, member, offset; } member[MAX_MEMBERS];
    int members;
    struct { size_t at; int var; } phi[MAX_PHIS];       /* each phi becomes a variable */
    int phis;
} parser;

static void fail(parser *s, const char *what, unsigned detail)
{
    if (!s->failed) snprintf(s->error, s->error_size, "%s (%u)", what, detail);
    s->failed = 1;
}

static id_info *ref(parser *s, uint32_t id)
{
    static id_info invalid;
    if (id < s->bound) return &s->id[id];
    fail(s, "id out of range", id);
    memset(&invalid, 0, sizeof invalid);
    return &invalid;
}

static int emit(parser *s, ir_op op, int a, int b, int c, uint32_t imm)
{
    int n = ir_emit3(s->p, op, a, b, c, imm);
    if (n < 0) { fail(s, "shader too long", IR_MAX); return 0; }
    return n;
}

static int value(parser *s, uint32_t id)
{
    const id_info *i = ref(s, id);
    if (i->k != K_VALUE) { fail(s, "operand is not a supported value", id); return 0; }
    return i->val;
}

static void define(parser *s, uint32_t id, kind k, int val)
{
    id_info *i = ref(s, id);
    i->k = k;
    i->val = val;
}

static int constant(parser *s, uint32_t literal) { return emit(s, IR_CONST, 0, 0, 0, literal); }
static int negate(parser *s, int v);
static int invocation_id(parser *s, int component) { return emit(s, IR_ID, 0, 0, 0, (uint32_t)component); }

/* x + size.x * (y + size.y * z) of the local id */
static int local_index(parser *s)
{
    int z = emit(s, IR_MUL, invocation_id(s, 5), constant(s, s->p->local[1]), 0, 0);
    int yz = emit(s, IR_ADD, invocation_id(s, 4), z, 0, 0);
    int rows = emit(s, IR_MUL, yz, constant(s, s->p->local[0]), 0, 0);
    return emit(s, IR_ADD, invocation_id(s, 3), rows, 0, 0);
}
static int invert(parser *s, int v) { return emit(s, IR_XOR, v, constant(s, ~0u), 0, 0); }

/* The element a member of a block starts at. */
static int member_element(parser *s, uint32_t type, uint32_t member)
{
    for (int i = 0; i < s->members; i++)
        if (s->member[i].type == type && s->member[i].member == member) return (int)(s->member[i].offset / 4);
    fail(s, "member without an offset", member);
    return 0;
}

static void pointer(parser *s, uint32_t id, int slot, int element)
{
    define(s, id, K_PTR, element);
    ref(s, id)->slot = slot;
}

/* Turns a pointer operand into a buffer and element. Returns 0 on failure. */
static int element_of(parser *s, uint32_t id, int *slot, int *element)
{
    const id_info *i = ref(s, id);
    if (i->k == K_PTR) *slot = i->slot, *element = i->val;
    else if (i->k == K_SHARED) *slot = IR_SHARED_BUFFER, *element = constant(s, (uint32_t)i->val);
    else { fail(s, "unsupported pointer", id); return 0; }
    return 1;
}

static int atomic(parser *s, unsigned aop, int slot, int element, int value_)
{
    return emit(s, IR_ATOMIC, element, value_, 0, (uint32_t)slot | aop << 8);
}

/* OpAtomic*: returns nonzero if op is one. */
static int atomic_instruction(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
    static const struct { uint16_t op, aop; } table[] = {
        { SpvOpAtomicIAdd, IR_AOP_ADD }, { SpvOpAtomicISub, IR_AOP_ADD }, { SpvOpAtomicIIncrement, IR_AOP_ADD },
        { SpvOpAtomicIDecrement, IR_AOP_ADD }, { SpvOpAtomicAnd, IR_AOP_AND }, { SpvOpAtomicOr, IR_AOP_OR },
        { SpvOpAtomicXor, IR_AOP_XOR }, { SpvOpAtomicExchange, IR_AOP_XCHG }, { SpvOpAtomicSMin, IR_AOP_SMIN },
        { SpvOpAtomicSMax, IR_AOP_SMAX }, { SpvOpAtomicUMin, IR_AOP_UMIN }, { SpvOpAtomicUMax, IR_AOP_UMAX } };
    int slot, element, r;

    if (op == SpvOpAtomicStore) {
        if (len >= 5 && element_of(s, w[1], &slot, &element))
            emit(s, IR_WRITE, element, value(s, w[4]), 0, (uint32_t)slot);
        else fail(s, "unsupported atomic", op);
        return 1;
    }
    if (op == SpvOpAtomicLoad) {
        if (len >= 6 && element_of(s, w[3], &slot, &element))
            define(s, w[2], K_VALUE, emit(s, IR_LOAD, element, 0, 0, (uint32_t)slot));
        else fail(s, "unsupported atomic", op);
        return 1;
    }
    if (op == SpvOpAtomicCompareExchange) {
        if (len >= 9 && element_of(s, w[3], &slot, &element))
            define(s, w[2], K_VALUE, emit(s, IR_CMPXCHG, element, value(s, w[7]), value(s, w[8]),
                                          (uint32_t)slot | IR_AOP_CMPXCHG << 8));
        else fail(s, "unsupported atomic", op);
        return 1;
    }
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++) {
        if (table[i].op != op) continue;
        int unit = op == SpvOpAtomicIIncrement || op == SpvOpAtomicIDecrement;
        if (len < (unit ? 6u : 7u) || !element_of(s, w[3], &slot, &element)) { fail(s, "unsupported atomic", op); return 1; }
        r = unit ? constant(s, op == SpvOpAtomicIIncrement ? 1 : ~0u) : value(s, w[6]);
        if (op == SpvOpAtomicISub) r = negate(s, r);
        define(s, w[2], K_VALUE, atomic(s, table[i].aop, slot, element, r));
        return 1;
    }
    return 0;
}

/* block.member or block.member[index] */
static void access_chain(parser *s, const uint32_t *w, unsigned len)
{
    const id_info *base = ref(s, w[3]);
    if (base->k == K_ID_VECTOR && len == 5 && ref(s, w[4])->is_const && ref(s, w[4])->literal < 3) {
        define(s, w[2], K_PTR_ID, base->val + (int)ref(s, w[4])->literal);
        return;
    }
    if (base->k == K_SHARED && len == 5) {          /* shared_array[index] */
        if (!ref(s, ref(s, w[1])->pointee)->scalar) { fail(s, "only scalar elements", w[3]); return; }
        int index = value(s, w[4]);
        if (base->val) index = emit(s, IR_ADD, index, constant(s, (uint32_t)base->val), 0, 0);
        pointer(s, w[2], IR_SHARED_BUFFER, index);
        return;
    }
    if (base->k != K_BUFFER || (len != 5 && len != 6) || !ref(s, w[4])->is_const) {
        fail(s, "unsupported access chain", w[3]);
        return;
    }
    if (!ref(s, ref(s, w[1])->pointee)->scalar) { fail(s, "only scalar elements", w[3]); return; }
    int element = member_element(s, (uint32_t)base->block, ref(s, w[4])->literal), slot = base->val;
    int index = len == 6 ? value(s, w[5]) : constant(s, (uint32_t)element);
    if (len == 6 && element) index = emit(s, IR_ADD, index, constant(s, (uint32_t)element), 0, 0);
    pointer(s, w[2], slot, index);
}

/* Signed comparison is unsigned comparison with the sign bits flipped. */
static int less_than(parser *s, int a, int b, int is_signed)
{
    if (is_signed) {
        int sign = constant(s, 0x80000000u);
        a = emit(s, IR_XOR, a, sign, 0, 0);
        b = emit(s, IR_XOR, b, sign, 0, 0);
    }
    return emit(s, IR_ULT, a, b, 0, 0);
}

static int negate(parser *s, int v) { return emit(s, IR_ADD, invert(s, v), constant(s, 1), 0, 0); }
static int flip_sign(parser *s, int v) { return emit(s, IR_XOR, v, constant(s, 0x80000000u), 0, 0); }
static int either(parser *s, int a, int b) { return emit(s, IR_OR, a, b, 0, 0); }

/* Copies of the sign bit fill the positions the logical shift leaves empty. */
static int arithmetic_shift(parser *s, int a, int b)
{
    int negative = less_than(s, a, constant(s, 0), 1);
    int flipped = emit(s, IR_XOR, a, negative, 0, 0);
    return emit(s, IR_XOR, emit(s, IR_SHR, flipped, b, 0, 0), negative, 0, 0);
}

static int op1(parser *s, ir_op op, int a) { return emit(s, op, a, 0, 0, 0); }
static int op2(parser *s, ir_op op, int a, int b) { return emit(s, op, a, b, 0, 0); }
static int select_if(parser *s, int condition, int a, int b) { return emit(s, IR_SELECT, a, b, condition, 0); }
static int float_constant(parser *s, float f) { return constant(s, ir_from_float(f)); }

/* As Intel does it: a reciprocal and a multiply, within the 2.5 ULP allowed. */
static int divide(parser *s, int a, int b) { return op2(s, IR_FMUL, a, op1(s, IR_INV, b)); }

/* Signed division through the unsigned one, on the magnitudes. SPIR-V has two
 * remainders: SRem takes the sign of a, SMod the sign of b. */
static int signed_divide(parser *s, int a, int b, unsigned spirv_op)
{
    int zero = constant(s, 0);
    int a_negative = less_than(s, a, zero, 1), b_negative = less_than(s, b, zero, 1);
    int x = select_if(s, a_negative, negate(s, a), a), y = select_if(s, b_negative, negate(s, b), b);
    if (spirv_op == SpvOpSDiv) {
        int q = op2(s, IR_UDIV, x, y);
        return select_if(s, op2(s, IR_XOR, a_negative, b_negative), negate(s, q), q);
    }
    int r = op2(s, IR_UREM, x, y);
    r = select_if(s, a_negative, negate(s, r), r);
    if (spirv_op == SpvOpSRem) return r;
    int differs = op2(s, IR_AND, invert(s, op2(s, IR_IEQ, r, zero)), op2(s, IR_XOR, a_negative, b_negative));
    return select_if(s, differs, op2(s, IR_ADD, r, b), r);
}

/* The GLSL.std.450 instructions supported. w: the OpExtInst words. */
static void extended(parser *s, const uint32_t *w, unsigned len)
{
    int x[3] = { 0, 0, 0 }, r;
    if (len < 6 || len > 8) { fail(s, "unsupported extended instruction", len); return; }
    for (unsigned i = 0; i < len - 5; i++) x[i] = value(s, w[5 + i]);
    const int a = x[0], b = x[1], c = x[2];

#define PICK(if_true, a, b) emit(s, IR_SELECT, a, b, if_true, 0)
    switch (w[4]) {
    case GLSLstd450FAbs: r = emit(s, IR_AND, a, constant(s, 0x7FFFFFFFu), 0, 0); break;
    case GLSLstd450SAbs: r = PICK(less_than(s, a, constant(s, 0), 1), negate(s, a), a); break;
    case GLSLstd450UMin: r = PICK(less_than(s, b, a, 0), b, a); break;
    case GLSLstd450UMax: r = PICK(less_than(s, a, b, 0), b, a); break;
    case GLSLstd450SMin: r = PICK(less_than(s, b, a, 1), b, a); break;
    case GLSLstd450SMax: r = PICK(less_than(s, a, b, 1), b, a); break;
    case GLSLstd450FMin: r = PICK(emit(s, IR_FLT, b, a, 0, 0), b, a); break;
    case GLSLstd450FMax: r = PICK(emit(s, IR_FLT, a, b, 0, 0), b, a); break;
    case GLSLstd450UClamp:
    case GLSLstd450SClamp: {
        int is_signed = w[4] == GLSLstd450SClamp;
        int low = PICK(less_than(s, a, b, is_signed), b, a);
        r = PICK(less_than(s, c, low, is_signed), c, low);
        break;
    }
    case GLSLstd450FClamp: {
        int low = PICK(emit(s, IR_FLT, a, b, 0, 0), b, a);
        r = PICK(emit(s, IR_FLT, c, low, 0, 0), c, low);
        break;
    }
    case GLSLstd450Floor:       r = op1(s, IR_FLOOR, a); break;
    case GLSLstd450Ceil:        r = flip_sign(s, op1(s, IR_FLOOR, flip_sign(s, a))); break;
    case GLSLstd450Trunc:       r = op1(s, IR_TRUNC, a); break;
    case GLSLstd450Round:
    case GLSLstd450RoundEven:   r = op1(s, IR_ROUND, a); break;
    case GLSLstd450Fract:       r = op1(s, IR_FRACT, a); break;
    case GLSLstd450Sqrt:        r = op1(s, IR_SQRT, a); break;
    case GLSLstd450InverseSqrt: r = op1(s, IR_RSQ, a); break;
    case GLSLstd450Sin:         r = op1(s, IR_SIN, a); break;
    case GLSLstd450Cos:         r = op1(s, IR_COS, a); break;
    case GLSLstd450Tan:         r = divide(s, op1(s, IR_SIN, a), op1(s, IR_COS, a)); break;
    case GLSLstd450Pow:         r = op2(s, IR_POW, a, b); break;
    case GLSLstd450Exp2:        r = op1(s, IR_EXP2, a); break;
    case GLSLstd450Log2:        r = op1(s, IR_LOG2, a); break;
    case GLSLstd450Exp:         r = op1(s, IR_EXP2, op2(s, IR_FMUL, a, float_constant(s, 1.44269504f))); break;
    case GLSLstd450Log:         r = op2(s, IR_FMUL, op1(s, IR_LOG2, a), float_constant(s, 0.69314718f)); break;
    case GLSLstd450Radians:     r = op2(s, IR_FMUL, a, float_constant(s, 0.01745329252f)); break;
    case GLSLstd450Degrees:     r = op2(s, IR_FMUL, a, float_constant(s, 57.29577951f)); break;
    case GLSLstd450Fma:         r = op2(s, IR_FADD, op2(s, IR_FMUL, a, b), c); break;
    case GLSLstd450FMix:
        r = op2(s, IR_FADD, a, op2(s, IR_FMUL, op2(s, IR_FADD, b, flip_sign(s, a)), c));
        break;
    case GLSLstd450Step:        /* b < a ? 0 : 1 */
        r = select_if(s, op2(s, IR_FLT, b, a), constant(s, 0), float_constant(s, 1));
        break;
    case GLSLstd450FSign: {
        int zero = constant(s, 0);
        r = select_if(s, op2(s, IR_FLT, a, zero), float_constant(s, -1), zero);
        r = select_if(s, op2(s, IR_FLT, zero, a), float_constant(s, 1), r);
        break;
    }
    case GLSLstd450SSign: {
        int zero = constant(s, 0);
        r = select_if(s, less_than(s, a, zero, 1), constant(s, ~0u), zero);
        r = select_if(s, less_than(s, zero, a, 1), constant(s, 1), r);
        break;
    }
    default: fail(s, "unsupported extended instruction", w[4]); return;
    }
#undef PICK
    define(s, w[2], K_VALUE, r);
}

static void barrier(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
    int control = op == SpvOpControlBarrier;
    if (len < (control ? 4u : 3u) || !ref(s, w[len - 1])->is_const) { fail(s, "unsupported barrier", op); return; }
    if (ref(s, w[len - 1])->literal & SpvMemorySemanticsUniformMemoryMask) emit(s, IR_FENCE, 0, 0, 0, 0);
    if (control && ref(s, w[1])->literal == SpvScopeWorkgroup) emit(s, IR_BARRIER, 0, 0, 0, 0);
}

/* One non-branching instruction inside a function. */
static void instruction(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
#define NEED(n) do { if (len < (n)) { fail(s, "truncated instruction", op); return; } } while (0)
    int a, b;
    if (atomic_instruction(s, op, w, len)) return;
    if (op == SpvOpControlBarrier || op == SpvOpMemoryBarrier) { barrier(s, op, w, len); return; }
    switch (op) {
    case SpvOpPhi:
        for (int i = 0; i < s->phis; i++)
            if (s->w + s->phi[i].at == w)
                define(s, w[2], K_VALUE, emit(s, IR_OR, s->phi[i].var, s->phi[i].var, 0, 0));
        return;
    case SpvOpVariable:
        NEED(4);
        define(s, w[2], K_VARIABLE, emit(s, IR_VAR, s->zero, 0, 0, 0));
        return;
    case SpvOpAccessChain:
    case SpvOpInBoundsAccessChain:
        NEED(5);
        access_chain(s, w, len);
        return;
    case SpvOpLoad: {
        NEED(4);
        const id_info *from = ref(s, w[3]);
        if (from->k == K_VARIABLE)      /* a copy, as later stores must not change it */
            define(s, w[2], K_VALUE, emit(s, IR_OR, from->val, from->val, 0, 0));
        else if (from->k == K_PTR) define(s, w[2], K_VALUE, emit(s, IR_LOAD, from->val, 0, 0, (uint32_t)from->slot));
        else if (from->k == K_SHARED) {
            define(s, w[2], K_VALUE, emit(s, IR_LOAD, constant(s, (uint32_t)from->val), 0, 0, IR_SHARED_BUFFER));
        }
        else if (from->k == K_PTR_ID) define(s, w[2], K_VALUE, invocation_id(s, from->val));
        else if (from->k == K_ID_VECTOR) define(s, w[2], K_LOADED_ID, from->val);
        else if (from->k == K_LOCAL_INDEX) define(s, w[2], K_VALUE, local_index(s));
        else fail(s, "unsupported load", w[3]);
        return;
    }
    case SpvOpCompositeExtract:
        NEED(5);
        if (ref(s, w[3])->k != K_LOADED_ID || w[4] > 2) fail(s, "unsupported composite", w[3]);
        else define(s, w[2], K_VALUE, invocation_id(s, ref(s, w[3])->val + (int)w[4]));
        return;
    case SpvOpStore: {
        NEED(3);
        const id_info *to = ref(s, w[1]);
        if (to->k == K_VARIABLE) emit(s, IR_STORE, to->val, value(s, w[2]), 0, 0);
        else if (to->k == K_PTR) emit(s, IR_WRITE, to->val, value(s, w[2]), 0, (uint32_t)to->slot);
        else if (to->k == K_SHARED)
            emit(s, IR_WRITE, constant(s, (uint32_t)to->val), value(s, w[2]), 0, IR_SHARED_BUFFER);
        else fail(s, "unsupported store", w[1]);
        return;
    }
    default:
        break;
    }

    if (op == SpvOpExtInst) { extended(s, w, len); return; }

    /* result = f(operands) */
    NEED(4);
    a = value(s, w[3]);
    switch (op) {
    case SpvOpSNegate:      define(s, w[2], K_VALUE, negate(s, a)); return;
    case SpvOpFNegate:      define(s, w[2], K_VALUE, flip_sign(s, a)); return;
    case SpvOpConvertSToF:  define(s, w[2], K_VALUE, emit(s, IR_I2F, a, 0, 0, 0)); return;
    case SpvOpConvertFToU:  define(s, w[2], K_VALUE, emit(s, IR_F2U, a, 0, 0, 0)); return;
    case SpvOpConvertFToS:  define(s, w[2], K_VALUE, emit(s, IR_F2I, a, 0, 0, 0)); return;
    default: break;
    }
    if (op == SpvOpNot || op == SpvOpLogicalNot) { define(s, w[2], K_VALUE, invert(s, a)); return; }
    if (op == SpvOpBitcast) { define(s, w[2], K_VALUE, a); return; }
    if (op == SpvOpConvertUToF) { define(s, w[2], K_VALUE, emit(s, IR_U2F, a, 0, 0, 0)); return; }
    NEED(5);
    b = value(s, w[4]);
    int r;
    switch (op) {
    case SpvOpIAdd:                 r = emit(s, IR_ADD, a, b, 0, 0); break;
    case SpvOpISub:                 r = emit(s, IR_ADD, a, emit(s, IR_ADD, invert(s, b), constant(s, 1), 0, 0), 0, 0); break;
    case SpvOpIMul:                 r = emit(s, IR_MUL, a, b, 0, 0); break;
    case SpvOpBitwiseAnd: case SpvOpLogicalAnd: r = emit(s, IR_AND, a, b, 0, 0); break;
    case SpvOpBitwiseOr:  case SpvOpLogicalOr:  r = emit(s, IR_OR, a, b, 0, 0); break;
    case SpvOpBitwiseXor:           r = emit(s, IR_XOR, a, b, 0, 0); break;
    case SpvOpShiftLeftLogical:     r = emit(s, IR_SHL, a, b, 0, 0); break;
    case SpvOpShiftRightLogical:    r = emit(s, IR_SHR, a, b, 0, 0); break;
    case SpvOpIEqual:               r = emit(s, IR_IEQ, a, b, 0, 0); break;
    case SpvOpINotEqual:            r = invert(s, emit(s, IR_IEQ, a, b, 0, 0)); break;
    case SpvOpULessThan:            r = less_than(s, a, b, 0); break;
    case SpvOpSLessThan:            r = less_than(s, a, b, 1); break;
    case SpvOpUGreaterThan:         r = less_than(s, b, a, 0); break;
    case SpvOpSGreaterThan:         r = less_than(s, b, a, 1); break;
    case SpvOpULessThanEqual:       r = invert(s, less_than(s, b, a, 0)); break;
    case SpvOpSLessThanEqual:       r = invert(s, less_than(s, b, a, 1)); break;
    case SpvOpUGreaterThanEqual:    r = invert(s, less_than(s, a, b, 0)); break;
    case SpvOpSGreaterThanEqual:    r = invert(s, less_than(s, a, b, 1)); break;
    case SpvOpFAdd:                 r = emit(s, IR_FADD, a, b, 0, 0); break;
    case SpvOpFMul:                 r = emit(s, IR_FMUL, a, b, 0, 0); break;
    case SpvOpUDiv:                 r = op2(s, IR_UDIV, a, b); break;
    case SpvOpUMod:                 r = op2(s, IR_UREM, a, b); break;
    case SpvOpSDiv:
    case SpvOpSRem:
    case SpvOpSMod:                 r = signed_divide(s, a, b, op); break;
    case SpvOpFDiv:                 r = divide(s, a, b); break;
    case SpvOpFMod:                 /* a - b * floor(a / b) */
        r = op2(s, IR_FADD, a, flip_sign(s, op2(s, IR_FMUL, b, op1(s, IR_FLOOR, divide(s, a, b)))));
        break;
    case SpvOpFSub:                 r = emit(s, IR_FADD, a, flip_sign(s, b), 0, 0); break;
    case SpvOpShiftRightArithmetic: r = arithmetic_shift(s, a, b); break;
    case SpvOpFOrdEqual:            r = emit(s, IR_FEQ, a, b, 0, 0); break;
    case SpvOpFUnordNotEqual:       r = invert(s, emit(s, IR_FEQ, a, b, 0, 0)); break;
    case SpvOpFOrdNotEqual:         r = either(s, emit(s, IR_FLT, a, b, 0, 0), emit(s, IR_FLT, b, a, 0, 0)); break;
    case SpvOpFOrdLessThan:         r = emit(s, IR_FLT, a, b, 0, 0); break;
    case SpvOpFOrdGreaterThan:      r = emit(s, IR_FLT, b, a, 0, 0); break;
    case SpvOpFOrdLessThanEqual:    r = either(s, emit(s, IR_FLT, a, b, 0, 0), emit(s, IR_FEQ, a, b, 0, 0)); break;
    case SpvOpFOrdGreaterThanEqual: r = either(s, emit(s, IR_FLT, b, a, 0, 0), emit(s, IR_FEQ, a, b, 0, 0)); break;
    case SpvOpSelect:
        NEED(6);
        r = emit(s, IR_SELECT, b, value(s, w[5]), a, 0);
        break;
    default:
        fail(s, "unsupported SPIR-V opcode", op);
        return;
    }
    define(s, w[2], K_VALUE, r);
#undef NEED
}

static size_t label_offset(parser *s, uint32_t id)
{
    const id_info *i = ref(s, id);
    if (i->k != K_LABEL) { fail(s, "not a label", id); return s->n; }
    return (size_t)i->val;
}

/* At the end of a block: write the incoming value of every phi it feeds. */
static void feed_phis(parser *s, uint32_t label)
{
    for (int i = 0; i < s->phis; i++) {
        const uint32_t *w = s->w + s->phi[i].at;
        unsigned len = w[0] >> 16;
        for (unsigned k = 3; k + 1 < len; k += 2)
            if (w[k + 1] == label) emit(s, IR_STORE, s->phi[i].var, value(s, w[k]), 0, 0);
    }
}

/* The block at this label contains nothing but a branch to target. */
static int only_branches_to(parser *s, uint32_t label, uint32_t target)
{
    size_t at = label_offset(s, label) + 2;
    return target && at + 1 < s->n && (s->w[at] & 0xFFFF) == SpvOpBranch && s->w[at + 1] == target;
}

/* Translates blocks from label until control reaches stop (0: until return). */
static void region(parser *s, uint32_t label, uint32_t stop, uint32_t break_target, uint32_t loop_header)
{
    if (++s->depth > 64) { fail(s, "control flow too deep", s->depth); return; }
    while (!s->failed) {
        size_t at = label_offset(s, label) + 2;
        uint32_t merge = 0, continue_target = 0;
        int next_block = 0;

        while (!s->failed && !next_block) {
            if (at >= s->n) { fail(s, "block without terminator", label); break; }
            unsigned op = s->w[at] & 0xFFFF, len = s->w[at] >> 16;
            const uint32_t *w = s->w + at;
            if (!len || at + len > s->n) { fail(s, "truncated module", op); break; }
            at += len;
            if ((op == SpvOpBranch || op == SpvOpBranchConditional)) feed_phis(s, label);

            if (op == SpvOpLoopMerge && len >= 3 && label != loop_header) {
                /* the header block: translate the whole loop from here */
                merge = w[1];
                continue_target = w[2];
                emit(s, IR_LOOP, 0, 0, 0, 0);
                region(s, label, label, merge, label);      /* header .. back edge */
                (void)continue_target;
                emit(s, IR_ENDLOOP, 0, 0, 0, 0);
                label = merge;
                next_block = 1;
            } else if (op == SpvOpLoopMerge) {
                continue;                                   /* already inside it */
            } else if (op == SpvOpSelectionMerge && len >= 2) {
                merge = w[1];
            } else if (op == SpvOpBranch && len >= 2) {
                if (w[1] == stop) { s->depth--; return; }
                if (w[1] == break_target) {             /* break inside an if */
                    emit(s, IR_BREAK_IF, constant(s, ~0u), 0, 0, 0);
                    s->depth--;
                    return;
                }
                label = w[1];
                next_block = 1;
            } else if (op == SpvOpBranchConditional && len >= 4) {
                int c = value(s, w[1]);
                uint32_t yes = w[2], no = w[3];
                if (!merge && no == break_target) {         /* loop condition */
                    emit(s, IR_BREAK_IF, invert(s, c), 0, 0, 0);
                    label = yes;
                } else if (merge && no == merge && only_branches_to(s, yes, break_target)) {
                    emit(s, IR_BREAK_IF, c, 0, 0, 0);       /* if (c) break; */
                    label = merge;
                } else if (merge) {
                    emit(s, IR_IF, c, 0, 0, 0);
                    if (yes != merge) region(s, yes, merge, break_target, loop_header);
                    if (no != merge) {
                        emit(s, IR_ELSE, 0, 0, 0, 0);
                        region(s, no, merge, break_target, loop_header);
                    }
                    emit(s, IR_ENDIF, 0, 0, 0, 0);
                    label = merge;
                } else {
                    fail(s, "unstructured branch", yes);
                    break;
                }
                if (label == stop) { s->depth--; return; }
                next_block = 1;
            } else if (op == SpvOpReturn) {
                if (stop) fail(s, "return inside control flow", label);
                s->depth--;
                return;
            } else {
                instruction(s, op, w, len);
            }
        }
    }
    s->depth--;
}

/* Declarations: constants, decorations, global variables, labels. Returns the
 * label of the entry block. */
static uint32_t declarations(parser *s)
{
    uint32_t entry = 0, constants[256], shared = 0;
    int in_function = 0, functions = 0, nconstants = 0;

    for (size_t at = 5; at < s->n && !s->failed;) {
        unsigned op = s->w[at] & 0xFFFF, len = s->w[at] >> 16;
        const uint32_t *w = s->w + at;
        if (!len || at + len > s->n) { fail(s, "truncated module", op); break; }
        if (op == SpvOpExecutionMode && len >= 6 && w[2] == SpvExecutionModeLocalSize)
            memcpy(s->p->local, w + 3, 3 * sizeof *w);
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationBinding)
            ref(s, w[1])->binding = (int)w[3] + 1;                  /* 0: none */
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationDescriptorSet && w[3])
            fail(s, "only descriptor set 0", w[3]);
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationArrayStride && w[3] != 4)
            fail(s, "only tightly packed arrays (std430)", w[3]);
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationBuiltIn)
            ref(s, w[1])->builtin = (int)w[3] + 1;
        else if ((op == SpvOpTypeInt || op == SpvOpTypeFloat) && len >= 3 && w[2] != 32)
            fail(s, "only 32-bit types", w[2]);
        else if ((op == SpvOpTypeInt || op == SpvOpTypeFloat || op == SpvOpTypeBool) && len >= 2)
            ref(s, w[1])->scalar = 1;
        else if (op == SpvOpTypeArray && len >= 4) {
            if (ref(s, w[2])->scalar && ref(s, w[3])->is_const && ref(s, w[3])->literal <= IR_MAX_SHARED)
                ref(s, w[1])->length = (int)ref(s, w[3])->literal;
        }
        else if (op == SpvOpTypePointer && len >= 4)
            ref(s, w[1])->pointee = (int)w[3];
        else if (op == SpvOpMemberDecorate && len >= 5 && w[3] == SpvDecorationOffset) {
            if (s->members == MAX_MEMBERS) fail(s, "too many block members", MAX_MEMBERS);
            else {
                s->member[s->members].type = w[1];
                s->member[s->members].member = w[2];
                s->member[s->members++].offset = w[4];
            }
        }
        else if ((op == SpvOpConstant && len == 4) || ((op == SpvOpConstantTrue || op == SpvOpConstantFalse) && len == 3)) {
            id_info *i = ref(s, w[2]);
            i->is_const = 1;
            i->literal = op == SpvOpConstant ? w[3] : op == SpvOpConstantTrue ? ~0u : 0;
            if (nconstants < 256) constants[nconstants++] = w[2];
            else fail(s, "too many constants", 256);
        } else if (op == SpvOpVariable && len >= 4 && !in_function) {
            id_info *i = ref(s, w[2]);
            uint32_t storage = w[3];
            if (storage == SpvStorageClassWorkgroup) {
                const id_info *type = ref(s, (uint32_t)ref(s, w[1])->pointee);
                uint32_t size = type->scalar ? 1 : (uint32_t)type->length;
                if (!size || shared + size > IR_MAX_SHARED) fail(s, "unsupported shared variable", w[2]);
                else i->k = K_SHARED, i->val = (int)shared, shared += size;
            }
            else if (storage == SpvStorageClassInput && i->builtin == SpvBuiltInGlobalInvocationId + 1)
                i->k = K_ID_VECTOR, i->val = 0;
            else if (storage == SpvStorageClassInput && i->builtin == SpvBuiltInLocalInvocationId + 1)
                i->k = K_ID_VECTOR, i->val = 3;
            else if (storage == SpvStorageClassInput && i->builtin == SpvBuiltInWorkgroupId + 1)
                i->k = K_ID_VECTOR, i->val = 6;
            else if (storage == SpvStorageClassInput && i->builtin == SpvBuiltInLocalInvocationIndex + 1)
                i->k = K_LOCAL_INDEX;
            else if ((storage == SpvStorageClassUniform || storage == SpvStorageClassStorageBuffer) &&
                     i->binding >= 1 && i->binding <= IR_PUSH_BUFFER)
                i->k = K_BUFFER, i->val = i->binding - 1, i->block = ref(s, w[1])->pointee;
            else if (storage == SpvStorageClassPushConstant)
                i->k = K_BUFFER, i->val = IR_PUSH_BUFFER, i->block = ref(s, w[1])->pointee;
            else
                fail(s, "unsupported global variable", w[2]);
        } else if (op == SpvOpFunction) {
            in_function = 1;
            if (++functions > 1) fail(s, "only one function", functions);
        } else if (op == SpvOpFunctionEnd) {
            in_function = 0;
        } else if (op == SpvOpLabel && len >= 2) {
            define(s, w[1], K_LABEL, (int)at);
            if (!entry) entry = w[1];
        } else if (op == SpvOpPhi) {
            if (s->phis < MAX_PHIS) s->phi[s->phis++].at = at;
            else fail(s, "too many phis", MAX_PHIS);
        }
        at += len;
    }
    const uint32_t *local = s->p->local;
    if (!local[0] || !local[1] || !local[2] || local[0] > IR_MAX_LOCAL || local[1] > IR_MAX_LOCAL ||
        local[2] > IR_MAX_LOCAL || (uint64_t)local[0] * local[1] * local[2] > IR_MAX_LOCAL)
        fail(s, "unsupported workgroup size", local[0]);
    if (!entry) fail(s, "no function", 0);
    if (s->failed) return 0;
    if (shared)                                 /* a power of two, so indices wrap */
        for (s->p->shared = 1; s->p->shared < shared; s->p->shared *= 2) { }

    /* Values that must be visible everywhere come before any control flow. */
    s->zero = constant(s, 0);
    for (int i = 0; i < nconstants; i++)
        define(s, constants[i], K_VALUE, constant(s, s->id[constants[i]].literal));
    for (int i = 0; i < s->phis; i++)
        s->phi[i].var = emit(s, IR_VAR, s->zero, 0, 0, 0);
    return entry;
}

int spirv_to_ir(const uint32_t *words, size_t count, ir_program *out, char *error, size_t error_size)
{
    parser *s = calloc(1, sizeof *s);
    if (!s) return 1;
    s->w = words;
    s->n = count;
    s->p = out;
    s->error = error;
    s->error_size = error_size;
    out->count = 0;
    memset(out->local, 0, sizeof out->local);
    out->shared = 0;

    if (count < 5 || words[0] != SpvMagicNumber) fail(s, "not a SPIR-V module", 0);
    else if (words[3] > MAX_IDS) fail(s, "too many ids", words[3]);
    else {
        s->bound = words[3];
        uint32_t entry = declarations(s);
        if (!s->failed) region(s, entry, 0, 0, 0);
    }
    int failed = s->failed;
    free(s);
    return failed;
}

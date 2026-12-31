#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <spirv/unified1/spirv.h>
#include <spirv/unified1/GLSL.std.450.h>
#include "spirv_ir.h"

#define MAX_IDS 4096
#define MAX_PHIS 64
#define MAX_MEMBERS 256
#define MAX_CONSTANTS 1024

/* what a SPIR-V id stands for */
typedef enum {
    K_NONE,
    K_VALUE,            /* v: the IR index of each component */
    K_VARIABLE,         /* v: the IR_VAR of each component */
    K_PICKED,           /* one of a variable's components; val: IR index of which */
    K_BUFFER,           /* a global block; val: IR buffer, type: its struct */
    K_ID_VECTOR,        /* val: IR_ID component of x */
    K_LOCAL_INDEX,
    K_SHARED,           /* a shared variable; val: its first dword */
    K_PTR,              /* into memory; val: IR index of the first dword */
    K_PTR_ID,           /* val: IR_ID component */
    K_LABEL             /* val: its word offset */
} kind;

typedef struct {
    kind k;
    int val;
    int v[4], width;                        /* of values and variables */
    int is_const, binding, builtin;
    int slot;                               /* of K_PTR: the IR buffer */
    int type;                               /* of pointers and blocks: what they point to */
    int pointee;                            /* pointer types */
    size_t def;                             /* other types: their instruction */
    uint32_t stride;                        /* array types, in bytes */
    uint32_t literal;
} id_info;

typedef struct {
    const uint32_t *w;
    size_t n;
    id_info id[MAX_IDS];
    uint32_t bound;
    ir_program *p;
    int zero, depth, failed;
    uint32_t entry_point;
    /* The function being translated: where its result goes; if it returns
     * from more places than its end, it is wrapped in a loop that runs once
     * and returning is breaking out of it. returned: set when that also means
     * leaving the loops in between. */
    struct { int result[4], width, wrapped, returned, loops; } frame;
    /* The innermost loop. Its body normally ends by falling into the continue
     * block. A continue statement needs more: the body is made another loop
     * that runs once, continuing is breaking out of that one, and broke says
     * that the real loop is to be left too. retry asks for that. */
    struct { int broke, wrapped, retry; uint32_t header, continue_target; } loop;
    char *error;
    size_t error_size;
    struct { uint32_t type, member, offset; } member[MAX_MEMBERS];
    int members;
    struct { size_t at; int width, var[4]; } phi[MAX_PHIS];  /* each phi becomes variables */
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

/* Component c of a value; a scalar stands for all of them. */
static int comp(parser *s, uint32_t id, int c)
{
    const id_info *i = ref(s, id);
    if (i->k != K_VALUE || (i->width != 1 && c >= i->width)) { fail(s, "operand is not a supported value", id); return 0; }
    return i->v[i->width == 1 ? 0 : c];
}

static int value(parser *s, uint32_t id)
{
    if (ref(s, id)->width != 1) { fail(s, "operand is not a scalar", id); return 0; }
    return comp(s, id, 0);
}

static void define(parser *s, uint32_t id, kind k, int val)
{
    id_info *i = ref(s, id);
    i->k = k;
    i->val = val;
}

static void define_vector(parser *s, uint32_t id, int width, const int *v)
{
    id_info *i = ref(s, id);
    i->k = K_VALUE;
    i->width = width;
    memcpy(i->v, v, (size_t)width * sizeof *v);
}

static void define_value(parser *s, uint32_t id, int v) { define_vector(s, id, 1, &v); }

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

static unsigned type_op(parser *s, uint32_t type)
{
    size_t def = ref(s, type)->def;
    return def ? s->w[def] & 0xFFFF : 0;
}

/* Components of a scalar or vector type; 0 for anything else. */
static int width_of(parser *s, uint32_t type)
{
    unsigned op = type_op(s, type);
    if (op == SpvOpTypeInt || op == SpvOpTypeFloat || op == SpvOpTypeBool) return 1;
    if (op != SpvOpTypeVector) return 0;
    uint32_t n = s->w[ref(s, type)->def + 3];
    return n >= 2 && n <= 4 ? (int)n : 0;
}

/* Dwords a type takes where nothing dictates its layout, as in shared memory.
 * 0 if unsupported or too large. */
static uint32_t natural_size(parser *s, uint32_t type, int depth)
{
    unsigned op = type_op(s, type);
    size_t def = ref(s, type)->def;
    if (op == SpvOpTypeArray) {
        const id_info *length = ref(s, s->w[def + 3]);
        uint64_t size = (uint64_t)natural_size(s, s->w[def + 2], depth + 1) * (length->is_const ? length->literal : 0);
        return depth < 8 && size <= IR_MAX_SHARED ? (uint32_t)size : 0;
    }
    if (op == SpvOpTypeStruct) {
        uint64_t sum = 0;
        for (uint32_t m = 2; m < s->w[def] >> 16 && depth < 8; m++) {
            uint32_t size = natural_size(s, s->w[def + m], depth + 1);
            if (!size) return 0;
            sum += size;
        }
        return sum <= IR_MAX_SHARED ? (uint32_t)sum : 0;
    }
    return (uint32_t)width_of(s, type);
}

/* The dword a member of a block starts at. */
static uint32_t member_element(parser *s, uint32_t type, uint32_t member)
{
    for (int i = 0; i < s->members; i++)
        if (s->member[i].type == type && s->member[i].member == member) return s->member[i].offset / 4;
    fail(s, "member without an offset", member);
    return 0;
}

static void pointer(parser *s, uint32_t id, int slot, int element, uint32_t type)
{
    define(s, id, K_PTR, element);
    ref(s, id)->slot = slot;
    ref(s, id)->type = (int)type;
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

static int element_plus(parser *s, int element, int c)
{
    return c ? emit(s, IR_ADD, element, constant(s, (uint32_t)c), 0, 0) : element;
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
            define_value(s, w[2], emit(s, IR_LOAD, element, 0, 0, (uint32_t)slot));
        else fail(s, "unsupported atomic", op);
        return 1;
    }
    if (op == SpvOpAtomicCompareExchange) {
        if (len >= 9 && element_of(s, w[3], &slot, &element))
            define_value(s, w[2], emit(s, IR_CMPXCHG, element, value(s, w[7]), value(s, w[8]),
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
        define_value(s, w[2], atomic(s, table[i].aop, slot, element, r));
        return 1;
    }
    return 0;
}

/* Walks an access chain through structs, arrays and vectors down to a dword
 * offset: a constant part and, if there is any, a computed one. */
static void access_chain(parser *s, const uint32_t *w, unsigned len)
{
    const id_info *base = ref(s, w[3]);
    const id_info *first = len > 4 ? ref(s, w[4]) : base;
    if (base->k == K_ID_VECTOR && len == 5 && first->is_const && first->literal < 3) {
        define(s, w[2], K_PTR_ID, base->val + (int)first->literal);
        return;
    }
    if (base->k == K_VARIABLE && len == 5 && first->is_const && first->literal < (uint32_t)base->width) {
        int var = base->v[first->literal];          /* one component of a vector */
        id_info *i = ref(s, w[2]);
        i->k = K_VARIABLE, i->width = 1, i->v[0] = var;
        return;
    }
    if (base->k == K_VARIABLE && len == 5) {        /* a component known at run time */
        int which = value(s, w[4]);
        id_info *i = ref(s, w[2]);
        i->k = K_PICKED, i->val = which, i->width = base->width;
        memcpy(i->v, base->v, sizeof i->v);
        return;
    }
    if (base->k != K_BUFFER && base->k != K_SHARED && base->k != K_PTR) {
        fail(s, "unsupported access chain", w[3]);
        return;
    }
    int slot = base->k == K_BUFFER ? base->val : base->k == K_SHARED ? IR_SHARED_BUFFER : base->slot;
    int natural = slot == IR_SHARED_BUFFER;
    int computed = base->k == K_PTR ? base->val : -1;
    uint32_t fixed = base->k == K_SHARED ? (uint32_t)base->val : 0;
    uint32_t type = (uint32_t)base->type;

    for (unsigned k = 4; k < len && !s->failed; k++) {
        const id_info *index = ref(s, w[k]);
        unsigned op = type_op(s, type);
        size_t def = ref(s, type)->def;
        uint32_t stride, next;
        if (op == SpvOpTypeStruct) {
            uint32_t member = index->literal;
            if (!index->is_const || member + 2 >= s->w[def] >> 16) { fail(s, "unsupported member", w[3]); return; }
            if (natural)
                for (uint32_t m = 0; m < member; m++) fixed += natural_size(s, s->w[def + 2 + m], 0);
            else
                fixed += member_element(s, type, member);
            type = s->w[def + 2 + member];
            continue;
        }
        if (op == SpvOpTypeArray || op == SpvOpTypeRuntimeArray) {
            next = s->w[def + 2];
            stride = natural ? natural_size(s, next, 0) : ref(s, type)->stride / 4;
        } else if (op == SpvOpTypeVector) {
            next = s->w[def + 2];
            stride = 1;
        } else {
            fail(s, "unsupported type in access chain", type);
            return;
        }
        if (!stride) { fail(s, "array without a supported stride", type); return; }
        if (index->is_const) {
            fixed += index->literal * stride;
        } else {
            int at = value(s, w[k]);
            if (stride != 1) at = emit(s, IR_MUL, at, constant(s, stride), 0, 0);
            computed = computed < 0 ? at : emit(s, IR_ADD, computed, at, 0, 0);
        }
        type = next;
    }
    int element = computed < 0 ? constant(s, fixed)
                : fixed ? emit(s, IR_ADD, computed, constant(s, fixed), 0, 0) : computed;
    pointer(s, w[2], slot, element, type);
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

#define PICK(if_true, a, b) emit(s, IR_SELECT, a, b, if_true, 0)

/* The componentwise GLSL.std.450 instructions, on one component. */
static int extended_scalar(parser *s, uint32_t what, int a, int b, int c)
{
    int r;
    switch (what) {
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
        int is_signed = what == GLSLstd450SClamp;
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
    default: fail(s, "unsupported extended instruction", what); return 0;
    }
    return r;
}

static int dot(parser *s, const int *a, const int *b, int n)
{
    int sum = op2(s, IR_FMUL, a[0], b[0]);
    for (int c = 1; c < n; c++) sum = op2(s, IR_FADD, sum, op2(s, IR_FMUL, a[c], b[c]));
    return sum;
}

/* The GLSL.std.450 instructions supported. w: the OpExtInst words. */
static void extended(parser *s, const uint32_t *w, unsigned len)
{
    if (len < 6 || len > 8) { fail(s, "unsupported extended instruction", len); return; }
    int n = width_of(s, w[1]), r[4], x[3][4] = { { 0 } };
    int operands = (int)len - 5, m = ref(s, w[5])->width;
    if (!n || m < 1) { fail(s, "unsupported extended instruction", w[4]); return; }
    for (int i = 0; i < operands; i++)
        for (int c = 0; c < m; c++) x[i][c] = comp(s, w[5 + i], c);
    const int *a = x[0], *b = x[1];

    switch (w[4]) {             /* the geometric ones */
    case GLSLstd450Length:
        define_value(s, w[2], op1(s, IR_SQRT, dot(s, a, a, m)));
        return;
    case GLSLstd450Distance: {
        for (int c = 0; c < m; c++) r[c] = op2(s, IR_FADD, a[c], flip_sign(s, b[c]));
        define_value(s, w[2], op1(s, IR_SQRT, dot(s, r, r, m)));
        return;
    }
    case GLSLstd450Normalize: {
        int scale = op1(s, IR_RSQ, dot(s, a, a, m));
        for (int c = 0; c < m; c++) r[c] = op2(s, IR_FMUL, a[c], scale);
        define_vector(s, w[2], n, r);
        return;
    }
    case GLSLstd450Cross:
        for (int c = 0; c < 3; c++) {
            int u = (c + 1) % 3, v = (c + 2) % 3;
            r[c] = op2(s, IR_FADD, op2(s, IR_FMUL, a[u], b[v]), flip_sign(s, op2(s, IR_FMUL, a[v], b[u])));
        }
        define_vector(s, w[2], 3, r);
        return;
    case GLSLstd450Reflect: {   /* a - 2 dot(b, a) b */
        int twice = op2(s, IR_FMUL, dot(s, b, a, m), float_constant(s, 2));
        for (int c = 0; c < m; c++) r[c] = op2(s, IR_FADD, a[c], flip_sign(s, op2(s, IR_FMUL, twice, b[c])));
        define_vector(s, w[2], n, r);
        return;
    }
    default:
        break;
    }
    for (int c = 0; c < n && !s->failed; c++) {
        int y[3] = { 0, 0, 0 };
        for (int i = 0; i < operands; i++) y[i] = comp(s, w[5 + i], c);
        r[c] = extended_scalar(s, w[4], y[0], y[1], y[2]);
    }
    define_vector(s, w[2], n, r);
}
#undef PICK

/* Loads of every component a pointer or variable gives. */
static void load(parser *s, const uint32_t *w)
{
    const id_info *from = ref(s, w[3]);
    int n = width_of(s, w[1]), r[4], slot, element;
    if (!n) { fail(s, "only scalars and vectors can be loaded", w[3]); return; }
    if (from->k == K_VARIABLE) {        /* copies, as later stores must not change them */
        for (int c = 0; c < n; c++) r[c] = emit(s, IR_OR, from->v[c], from->v[c], 0, 0);
    } else if (from->k == K_PICKED) {
        r[0] = emit(s, IR_OR, from->v[0], from->v[0], 0, 0);
        for (int c = 1; c < from->width; c++)
            r[0] = select_if(s, op2(s, IR_IEQ, from->val, constant(s, (uint32_t)c)), from->v[c], r[0]);
    } else if (from->k == K_PTR_ID) {
        r[0] = invocation_id(s, from->val);
    } else if (from->k == K_ID_VECTOR) {
        for (int c = 0; c < n; c++) r[c] = invocation_id(s, from->val + c);
    } else if (from->k == K_LOCAL_INDEX) {
        r[0] = local_index(s);
    } else {
        if (!element_of(s, w[3], &slot, &element)) return;
        for (int c = 0; c < n; c++) r[c] = emit(s, IR_LOAD, element_plus(s, element, c), 0, 0, (uint32_t)slot);
    }
    define_vector(s, w[2], n, r);
}

static void store(parser *s, const uint32_t *w)
{
    const id_info *to = ref(s, w[1]);
    int n = ref(s, w[2])->width, slot, element;
    if (n < 1) { fail(s, "only scalars and vectors can be stored", w[2]); return; }
    if (to->k == K_VARIABLE) {
        for (int c = 0; c < n; c++) emit(s, IR_STORE, to->v[c], comp(s, w[2], c), 0, 0);
    } else if (to->k == K_PICKED) {
        for (int c = 0; c < to->width; c++) {
            int here = op2(s, IR_IEQ, to->val, constant(s, (uint32_t)c));
            emit(s, IR_STORE, to->v[c], select_if(s, here, comp(s, w[2], 0), to->v[c]), 0, 0);
        }
    } else if (element_of(s, w[1], &slot, &element)) {
        for (int c = 0; c < n; c++) emit(s, IR_WRITE, element_plus(s, element, c), comp(s, w[2], c), 0, (uint32_t)slot);
    }
}

/* Instructions that take vectors apart, put them together or reduce them.
 * Returns nonzero if op is one. */
static int vector_instruction(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
    int r[16], n = 0;
    switch (op) {
    case SpvOpCompositeConstruct:
        for (unsigned k = 3; k < len; k++) {
            int m = ref(s, w[k])->width;
            if (m < 1 || n + m > 4) { fail(s, "unsupported composite", w[k]); return 1; }
            for (int c = 0; c < m; c++) r[n++] = comp(s, w[k], c);
        }
        break;
    case SpvOpCompositeExtract:
        if (len != 5 || w[4] >= (uint32_t)ref(s, w[3])->width) { fail(s, "unsupported composite", w[3]); return 1; }
        r[n++] = comp(s, w[3], (int)w[4]);
        break;
    case SpvOpCompositeInsert:
        n = width_of(s, w[1]);
        if (len != 6 || !n || w[5] >= (uint32_t)n) { fail(s, "unsupported composite", w[4]); return 1; }
        for (int c = 0; c < n; c++) r[c] = c == (int)w[5] ? value(s, w[3]) : comp(s, w[4], c);
        break;
    case SpvOpVectorShuffle: {
        int first = len > 5 ? ref(s, w[3])->width : 0;
        for (unsigned k = 5; k < len && n < 4; k++, n++)
            r[n] = w[k] == ~0u ? s->zero
                 : w[k] < (uint32_t)first ? comp(s, w[3], (int)w[k]) : comp(s, w[4], (int)w[k] - first);
        break;
    }
    case SpvOpVectorExtractDynamic:
    case SpvOpVectorInsertDynamic: {
        int insert = op == SpvOpVectorInsertDynamic;
        if (len != (insert ? 6u : 5u)) { fail(s, "truncated instruction", op); return 1; }
        int m = ref(s, w[3])->width, index = value(s, w[insert ? 5 : 4]);
        for (int c = 0; c < m; c++) {
            int here = op2(s, IR_IEQ, index, constant(s, (uint32_t)c));
            if (insert) r[n++] = select_if(s, here, value(s, w[4]), comp(s, w[3], c));
            else if (!c) r[0] = comp(s, w[3], 0);
            else r[0] = select_if(s, here, comp(s, w[3], c), r[0]);
        }
        if (!insert) n = 1;
        break;
    }
    case SpvOpCopyObject:
        n = ref(s, w[3])->width;
        for (int c = 0; c < n; c++) r[c] = comp(s, w[3], c);
        break;
    case SpvOpUndef:
        n = width_of(s, w[1]);
        for (int c = 0; c < n; c++) r[c] = s->zero;
        break;
    case SpvOpDot: {
        int m = len == 5 ? ref(s, w[3])->width : 0, a[4], b[4];
        if (m < 2) { fail(s, "unsupported dot", op); return 1; }
        for (int c = 0; c < m; c++) a[c] = comp(s, w[3], c), b[c] = comp(s, w[4], c);
        r[n++] = dot(s, a, b, m);
        break;
    }
    case SpvOpAny:
    case SpvOpAll: {
        int m = len == 4 ? ref(s, w[3])->width : 0;
        if (m < 1) { fail(s, "unsupported any/all", op); return 1; }
        r[0] = comp(s, w[3], 0);
        for (int c = 1; c < m; c++) r[0] = op2(s, op == SpvOpAny ? IR_OR : IR_AND, r[0], comp(s, w[3], c));
        n = 1;
        break;
    }
    default:
        return 0;
    }
    if (n < 1 || n > 4) fail(s, "unsupported vector", op);
    else define_vector(s, w[2], n, r);
    return 1;
}

static void barrier(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
    int control = op == SpvOpControlBarrier;
    if (len < (control ? 4u : 3u) || !ref(s, w[len - 1])->is_const) { fail(s, "unsupported barrier", op); return; }
    if (ref(s, w[len - 1])->literal & SpvMemorySemanticsUniformMemoryMask) emit(s, IR_FENCE, 0, 0, 0, 0);
    if (control && ref(s, w[1])->literal == SpvScopeWorkgroup) emit(s, IR_BARRIER, 0, 0, 0, 0);
}

/* Component c of the result of an arithmetic or logical instruction. */
static int componentwise(parser *s, unsigned op, const uint32_t *w, unsigned len, int c)
{
    int a = comp(s, w[3], c), b, r;
    switch (op) {
    case SpvOpSNegate:      return negate(s, a);
    case SpvOpFNegate:      return flip_sign(s, a);
    case SpvOpConvertSToF:  return emit(s, IR_I2F, a, 0, 0, 0);
    case SpvOpConvertUToF:  return emit(s, IR_U2F, a, 0, 0, 0);
    case SpvOpConvertFToU:  return emit(s, IR_F2U, a, 0, 0, 0);
    case SpvOpConvertFToS:  return emit(s, IR_F2I, a, 0, 0, 0);
    case SpvOpNot:
    case SpvOpLogicalNot:   return invert(s, a);
    case SpvOpBitcast:      return a;
    default: break;
    }
    if (len < 5) { fail(s, "unsupported SPIR-V opcode", op); return 0; }
    b = comp(s, w[4], c);
    switch (op) {
    case SpvOpIAdd:                 r = emit(s, IR_ADD, a, b, 0, 0); break;
    case SpvOpISub:                 r = emit(s, IR_ADD, a, negate(s, b), 0, 0); break;
    case SpvOpIMul:                 r = emit(s, IR_MUL, a, b, 0, 0); break;
    case SpvOpBitwiseAnd: case SpvOpLogicalAnd: r = emit(s, IR_AND, a, b, 0, 0); break;
    case SpvOpBitwiseOr:  case SpvOpLogicalOr:  r = emit(s, IR_OR, a, b, 0, 0); break;
    case SpvOpBitwiseXor: case SpvOpLogicalNotEqual: r = emit(s, IR_XOR, a, b, 0, 0); break;
    case SpvOpLogicalEqual:         r = invert(s, emit(s, IR_XOR, a, b, 0, 0)); break;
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
    case SpvOpFMul:
    case SpvOpVectorTimesScalar:    r = emit(s, IR_FMUL, a, b, 0, 0); break;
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
    case SpvOpSelect:               /* a chooses between b and the third operand */
        if (len < 6) { fail(s, "truncated instruction", op); return 0; }
        r = emit(s, IR_SELECT, b, comp(s, w[5], c), a, 0);
        break;
    default:
        fail(s, "unsupported SPIR-V opcode", op);
        return 0;
    }
    return r;
}

/* One non-branching instruction inside a function. */
static void instruction(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
#define NEED(n) do { if (len < (n)) { fail(s, "truncated instruction", op); return; } } while (0)
    if (atomic_instruction(s, op, w, len)) return;
    if (op == SpvOpControlBarrier || op == SpvOpMemoryBarrier) { barrier(s, op, w, len); return; }
    switch (op) {
    case SpvOpPhi:
        for (int i = 0; i < s->phis; i++) {
            if (s->w + s->phi[i].at != w) continue;
            int r[4];
            for (int c = 0; c < s->phi[i].width; c++) r[c] = emit(s, IR_OR, s->phi[i].var[c], s->phi[i].var[c], 0, 0);
            define_vector(s, w[2], s->phi[i].width, r);
        }
        return;
    case SpvOpVariable: {
        NEED(4);
        int n = width_of(s, (uint32_t)ref(s, w[1])->pointee);
        if (!n) { fail(s, "only scalar and vector local variables", w[2]); return; }
        id_info *i = ref(s, w[2]);
        i->k = K_VARIABLE, i->width = n;
        for (int c = 0; c < n; c++) i->v[c] = emit(s, IR_VAR, len >= 5 ? comp(s, w[4], c) : s->zero, 0, 0, 0);
        return;
    }
    case SpvOpAccessChain:
    case SpvOpInBoundsAccessChain:
        NEED(4);
        access_chain(s, w, len);
        return;
    case SpvOpLoad:
        NEED(4);
        load(s, w);
        return;
    case SpvOpStore:
        NEED(3);
        store(s, w);
        return;
    default:
        break;
    }

    if (op == SpvOpExtInst) { extended(s, w, len); return; }

    /* result = f(operands), one component at a time */
    NEED(4);
    if (vector_instruction(s, op, w, len)) return;
    int n = width_of(s, w[1]), r[4];
    if (!n) { fail(s, "unsupported result type", op); return; }
    for (int c = 0; c < n && !s->failed; c++) r[c] = componentwise(s, op, w, len, c);
    define_vector(s, w[2], n, r);
}
#undef NEED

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
            if (w[k + 1] == label)
                for (int c = 0; c < s->phi[i].width; c++) emit(s, IR_STORE, s->phi[i].var[c], comp(s, w[k], c), 0, 0);
    }
}

/* The block at this label contains nothing but a branch to target. */
static int only_branches_to(parser *s, uint32_t label, uint32_t target)
{
    size_t at = label_offset(s, label) + 2;
    return target && at + 1 < s->n && (s->w[at] & 0xFFFF) == SpvOpBranch && s->w[at + 1] == target;
}

static void region(parser *s, uint32_t label, uint32_t stop, uint32_t break_target, uint32_t loop_header);
static void call(parser *s, const uint32_t *w, unsigned len);

/* Leaves the innermost loop where condition is true. */
static void break_if(parser *s, int condition)
{
    if (s->loop.broke >= 0) emit(s, IR_STORE, s->loop.broke, condition, 0, 0);
    emit(s, IR_BREAK_IF, condition, 0, 0, 0);
}

static void leave_function(parser *s)
{
    if (!s->frame.wrapped) return;          /* this is its end */
    if (s->frame.loops) emit(s, IR_STORE, s->frame.returned, constant(s, ~0u), 0, 0);
    break_if(s, constant(s, ~0u));
}

/* The loop whose header block is header. */
static void loop_region(parser *s, uint32_t header, uint32_t merge, uint32_t continue_target)
{
    const int outer_broke = s->loop.broke, outer_wrapped = s->loop.wrapped, outer_retry = s->loop.retry;
    const uint32_t outer_header = s->loop.header, outer_continue = s->loop.continue_target;
    const int start = s->p->count;
    int wrapped = 0;

    s->frame.loops++;
    for (;;) {
        s->p->count = start;
        s->loop.header = header;
        s->loop.continue_target = continue_target != header ? continue_target : 0;
        s->loop.wrapped = wrapped;
        s->loop.retry = 0;
        s->loop.broke = wrapped ? emit(s, IR_VAR, s->zero, 0, 0, 0) : -1;
        emit(s, IR_LOOP, 0, 0, 0, 0);
        if (!wrapped) {
            region(s, header, header, merge, header);               /* header .. back edge */
            if (s->loop.retry && !s->failed) { wrapped = 1; continue; }
        } else {
            const int broke = s->loop.broke;
            emit(s, IR_STORE, broke, s->zero, 0, 0);
            emit(s, IR_LOOP, 0, 0, 0, 0);
            region(s, header, continue_target, merge, header);      /* the body */
            emit(s, IR_BREAK_IF, constant(s, ~0u), 0, 0, 0);
            emit(s, IR_ENDLOOP, 0, 0, 0, 0);
            emit(s, IR_BREAK_IF, broke, 0, 0, 0);
            s->loop.broke = -1;
            s->loop.continue_target = 0;
            region(s, continue_target, header, merge, header);      /* up to the back edge */
        }
        break;
    }
    emit(s, IR_ENDLOOP, 0, 0, 0, 0);
    s->frame.loops--;
    s->loop.broke = outer_broke, s->loop.wrapped = outer_wrapped, s->loop.retry = outer_retry;
    s->loop.header = outer_header, s->loop.continue_target = outer_continue;
    if (s->frame.returned >= 0) break_if(s, s->frame.returned);     /* returned from inside */
}

/* Translates blocks from label until control reaches stop (0: until return). */
static void region(parser *s, uint32_t label, uint32_t stop, uint32_t break_target, uint32_t loop_header)
{
    if (++s->depth > 64) { fail(s, "control flow too deep", s->depth); return; }
    while (!s->failed) {
        size_t at = label_offset(s, label) + 2;
        uint32_t merge = 0;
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
                loop_region(s, label, merge, w[2]);
                label = merge;
                next_block = 1;
            } else if (op == SpvOpLoopMerge) {
                continue;                                   /* already inside it */
            } else if (op == SpvOpSelectionMerge && len >= 2) {
                merge = w[1];
            } else if (op == SpvOpBranch && len >= 2) {
                if (w[1] == stop) { s->depth--; return; }
                if (w[1] == break_target) {                 /* inside an if */
                    break_if(s, constant(s, ~0u));
                    s->depth--;
                    return;
                }
                if (w[1] == s->loop.continue_target && stop != s->loop.header) {
                    if (s->loop.wrapped) emit(s, IR_BREAK_IF, constant(s, ~0u), 0, 0, 0);
                    else s->loop.retry = 1;                 /* a continue statement */
                    s->depth--;
                    return;
                }
                label = w[1];
                next_block = 1;
            } else if (op == SpvOpBranchConditional && len >= 4) {
                int c = value(s, w[1]);
                uint32_t yes = w[2], no = w[3];
                if (!merge && no == break_target) {         /* loop condition */
                    break_if(s, invert(s, c));
                    label = yes;
                } else if (merge && no == merge && only_branches_to(s, yes, break_target)) {
                    break_if(s, c);                         /* if (c) break; */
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
            } else if (op == SpvOpReturn || op == SpvOpReturnValue) {
                if (op == SpvOpReturnValue && len >= 2)
                    for (int c = 0; c < s->frame.width; c++)
                        emit(s, IR_STORE, s->frame.result[c], comp(s, w[1], c), 0, 0);
                leave_function(s);
                s->depth--;
                return;
            } else if (op == SpvOpUnreachable) {
                s->depth--;
                return;
            } else if (op == SpvOpFunctionCall && len >= 4) {
                call(s, w, len);
            } else {
                instruction(s, op, w, len);
            }
        }
    }
    s->depth--;
}

/* Translates the body of the function whose OpFunction is at def, its
 * parameters already bound. */
static void function_body(parser *s, size_t def)
{
    uint32_t first = 0;
    int returns = 0, at_end = 0;
    for (size_t at = def; at < s->n;) {
        unsigned op = s->w[at] & 0xFFFF, len = s->w[at] >> 16;
        if (!len || at + len > s->n || op == SpvOpFunctionEnd) break;
        if (op == SpvOpLabel && !first) first = s->w[at + 1];
        if (op != SpvOpLine && op != SpvOpNoLine) at_end = op == SpvOpReturn || op == SpvOpReturnValue;
        returns += op == SpvOpReturn || op == SpvOpReturnValue;
        at += len;
    }
    if (!first) { fail(s, "no function", 0); return; }

    s->frame.wrapped = returns != 1 || !at_end;
    s->frame.returned = -1;
    s->frame.loops = 0;
    s->loop.broke = -1;
    s->loop.continue_target = 0;
    if (s->frame.wrapped) {
        s->frame.returned = emit(s, IR_VAR, s->zero, 0, 0, 0);
        emit(s, IR_STORE, s->frame.returned, s->zero, 0, 0);
        emit(s, IR_LOOP, 0, 0, 0, 0);
    }
    region(s, first, 0, 0, 0);
    if (s->frame.wrapped) {
        emit(s, IR_BREAK_IF, constant(s, ~0u), 0, 0, 0);
        emit(s, IR_ENDLOOP, 0, 0, 0, 0);
    }
}

/* Calls are inlined. */
static void call(parser *s, const uint32_t *w, unsigned len)
{
    size_t def = ref(s, w[3])->def;
    if (!def || (s->w[def] & 0xFFFF) != SpvOpFunction) { fail(s, "not a function", w[3]); return; }

    unsigned argument = 4;
    for (size_t at = def + (s->w[def] >> 16); at + 3 <= s->n && (s->w[at] & 0xFFFF) == SpvOpFunctionParameter;
         at += s->w[at] >> 16) {
        if (argument >= len) { fail(s, "too few arguments", w[3]); return; }
        const id_info passed = *ref(s, w[argument++]);     /* by name: variables are shared */
        *ref(s, s->w[at + 2]) = passed;
    }

    const int width = width_of(s, w[1]);                   /* 0 for void */
    int result[4];
    for (int c = 0; c < width; c++) result[c] = emit(s, IR_VAR, s->zero, 0, 0, 0);

    const int outer_broke = s->loop.broke;
    const uint32_t outer_continue = s->loop.continue_target, outer_header = s->loop.header;
    int outer_result[4];
    const int outer_width = s->frame.width, outer_wrapped = s->frame.wrapped,
              outer_returned = s->frame.returned, outer_loops = s->frame.loops;
    memcpy(outer_result, s->frame.result, sizeof outer_result);
    memcpy(s->frame.result, result, (size_t)width * sizeof *result);
    s->frame.width = width;

    function_body(s, def);

    memcpy(s->frame.result, outer_result, sizeof outer_result);
    s->frame.width = outer_width, s->frame.wrapped = outer_wrapped;
    s->frame.returned = outer_returned, s->frame.loops = outer_loops;
    s->loop.broke = outer_broke;
    s->loop.continue_target = outer_continue;
    s->loop.header = outer_header;
    if (width) {
        int copy[4];
        for (int c = 0; c < width; c++) copy[c] = emit(s, IR_OR, result[c], result[c], 0, 0);
        define_vector(s, w[2], width, copy);
    }
}

/* Declarations: constants, decorations, global variables, functions, labels.
 * Returns the entry point's OpFunction. */
static size_t declarations(parser *s)
{
    size_t entry = 0;
    uint32_t shared = 0;
    static size_t constants[MAX_CONSTANTS];        /* where they are declared */
    int in_function = 0, nconstants = 0;

    for (size_t at = 5; at < s->n && !s->failed;) {
        unsigned op = s->w[at] & 0xFFFF, len = s->w[at] >> 16;
        const uint32_t *w = s->w + at;
        if (!len || at + len > s->n) { fail(s, "truncated module", op); break; }
        if (op == SpvOpEntryPoint && len >= 3)
            s->entry_point = w[2];
        else if (op == SpvOpExecutionMode && len >= 6 && w[2] == SpvExecutionModeLocalSize)
            memcpy(s->p->local, w + 3, 3 * sizeof *w);
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationBinding)
            ref(s, w[1])->binding = (int)w[3] + 1;                  /* 0: none */
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationDescriptorSet && w[3])
            fail(s, "only descriptor set 0", w[3]);
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationArrayStride) {
            if (w[3] % 4) fail(s, "unsupported array stride", w[3]);
            ref(s, w[1])->stride = w[3];
        }
        else if (op == SpvOpDecorate && len >= 4 && w[2] == SpvDecorationBuiltIn)
            ref(s, w[1])->builtin = (int)w[3] + 1;
        else if ((op == SpvOpTypeInt || op == SpvOpTypeFloat) && len >= 3 && w[2] != 32)
            fail(s, "only 32-bit types", w[2]);
        else if (((op == SpvOpTypeInt || op == SpvOpTypeFloat || op == SpvOpTypeBool || op == SpvOpTypeStruct) && len >= 2) ||
                 (op == SpvOpTypeRuntimeArray && len >= 3) ||
                 ((op == SpvOpTypeVector || op == SpvOpTypeArray) && len >= 4))
            ref(s, w[1])->def = at;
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
        else if (!in_function && len >= 3 &&
                 ((op == SpvOpConstant && len == 4) || op == SpvOpConstantTrue || op == SpvOpConstantFalse ||
                  op == SpvOpConstantComposite || op == SpvOpConstantNull || op == SpvOpUndef)) {
            id_info *i = ref(s, w[2]);
            if (op == SpvOpConstant || op == SpvOpConstantTrue || op == SpvOpConstantFalse) {
                i->is_const = 1;
                i->literal = op == SpvOpConstant ? w[3] : op == SpvOpConstantTrue ? ~0u : 0;
            }
            if (nconstants < MAX_CONSTANTS) constants[nconstants++] = at;
            else fail(s, "too many constants", MAX_CONSTANTS);
        } else if (op == SpvOpVariable && len >= 4 && !in_function) {
            id_info *i = ref(s, w[2]);
            uint32_t storage = w[3];
            uint32_t pointee = (uint32_t)ref(s, w[1])->pointee;
            if (storage == SpvStorageClassWorkgroup) {
                uint32_t size = natural_size(s, pointee, 0);
                if (!size || shared + size > IR_MAX_SHARED) fail(s, "unsupported shared variable", w[2]);
                else i->k = K_SHARED, i->val = (int)shared, i->type = (int)pointee, shared += size;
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
                     i->binding >= 1 && i->binding <= IR_PUSH_BUFFER && type_op(s, pointee) == SpvOpTypeStruct)
                i->k = K_BUFFER, i->val = i->binding - 1, i->type = (int)pointee;
            else if (storage == SpvStorageClassPushConstant)
                i->k = K_BUFFER, i->val = IR_PUSH_BUFFER, i->type = (int)pointee;
            else
                fail(s, "unsupported global variable", w[2]);
        } else if (op == SpvOpFunction && len >= 3) {
            in_function = 1;
            ref(s, w[2])->def = at;
            if (w[2] == s->entry_point) entry = at;
        } else if (op == SpvOpFunctionEnd) {
            in_function = 0;
        } else if (op == SpvOpLabel && len >= 2) {
            define(s, w[1], K_LABEL, (int)at);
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
    for (int i = 0; i < nconstants; i++) {
        const uint32_t *w = s->w + constants[i];
        unsigned op = w[0] & 0xFFFF, len = w[0] >> 16;
        if (op == SpvOpConstant || op == SpvOpConstantTrue || op == SpvOpConstantFalse) {
            define_value(s, w[2], constant(s, ref(s, w[2])->literal));
            continue;
        }
        /* vectors; other composites stay undefined and fail if used */
        int n = width_of(s, w[1]), r[4];
        if (!n || (op == SpvOpConstantComposite && len != 3u + (unsigned)n)) continue;
        for (int c = 0; c < n; c++) r[c] = op == SpvOpConstantComposite ? comp(s, w[3 + c], 0) : s->zero;
        define_vector(s, w[2], n, r);
    }
    for (int i = 0; i < s->phis; i++) {
        const uint32_t *w = s->w + s->phi[i].at;
        s->phi[i].width = width_of(s, w[1]);
        if (!s->phi[i].width) fail(s, "only scalar and vector phis", w[2]);
        for (int c = 0; c < s->phi[i].width; c++) s->phi[i].var[c] = emit(s, IR_VAR, s->zero, 0, 0, 0);
    }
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
        size_t entry = declarations(s);
        if (!s->failed) function_body(s, entry);
    }
    int failed = s->failed;
    free(s);
    return failed;
}

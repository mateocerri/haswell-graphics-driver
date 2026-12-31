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
#define MAX_FLAT 256            /* scalars in one value or local variable */
#define MAX_POOL (1 << 18)

/* what a SPIR-V id stands for */
typedef enum {
    K_NONE,
    /* A value or a local variable is a flat list of scalars, whatever its type:
     * columns, elements and members one after another. */
    K_VALUE,            /* parts: the IR index of each */
    K_VARIABLE,         /* parts: the IR_VAR of each */
    K_PICKED,           /* part of a variable, at a position computed at run time:
                         * val + n * step, val being its IR index */
    K_BUFFER,           /* a global block; val: IR buffer, type: its struct */
    K_ID_VECTOR,        /* val: IR_ID component of x */
    K_LOCAL_INDEX,
    K_SHARED,           /* a shared variable; val: its first dword */
    K_PTR,              /* into memory; val: IR index of the first dword */
    K_PTR_ID,           /* val: IR_ID component */
    K_LABEL             /* val: its word offset */
} kind;

/* How what a memory pointer points to is laid out, in dwords. natural: packed,
 * as nothing says otherwise. step: between the components of a vector. */
typedef struct { uint32_t matrix_stride, step; int natural, row_major; } shape;

typedef struct {
    kind k;
    int val;
    int first, width;                       /* parts, in the pool */
    int origin, step;                       /* of K_PICKED */
    int is_const, binding, builtin;
    int slot;                               /* of K_PTR: the IR buffer */
    shape shape;                            /* of K_PTR */
    int type;                               /* what a value is, or a pointer points to */
    int pointee;                            /* pointer types */
    size_t def;                             /* other types: their instruction */
    uint32_t stride;                        /* array types, in bytes */
    uint32_t literal;
} id_info;

/* The innermost loop or switch. A loop's body normally ends by falling into the
 * continue block. A continue statement needs more: the body is made another loop
 * that runs once, continuing is breaking out of that one, and broke says that
 * the real loop is to be left too. retry asks for that. A switch is a loop that
 * runs once; continued remembers that it was left in order to continue. */
typedef struct { int broke, wrapped, retry, continued; uint32_t header, continue_target; } breakable;

typedef struct {
    const uint32_t *w;
    size_t n;
    id_info id[MAX_IDS];
    int pool[MAX_POOL], pooled;
    uint32_t bound;
    ir_program *p;
    int zero, depth, failed;
    uint32_t entry_point;
    /* The function being translated: where its result goes; if it returns
     * from more places than its end, it is wrapped in a loop that runs once
     * and returning is breaking out of it. returned: set when that also means
     * leaving the loops in between. */
    struct { int result, width, wrapped, returned, loops; } frame;
    breakable loop;
    char *error;
    size_t error_size;
    struct { uint32_t type, member, offset, matrix_stride; int row_major; } member[MAX_MEMBERS];
    int members;
    struct { size_t at; int width, var; } phi[MAX_PHIS];    /* each phi becomes variables */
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

static int op2(parser *s, ir_op op, int a, int b);
static int select_if(parser *s, int condition, int a, int b);
static int dot(parser *s, const int *a, const int *b, int n);
static void variable(parser *s, const uint32_t *w, unsigned len);

static int emit(parser *s, ir_op op, int a, int b, int c, uint32_t imm)
{
    int n = ir_emit3(s->p, op, a, b, c, imm);
    if (n < 0) { fail(s, "shader too long", IR_MAX); return 0; }
    return n;
}

/* Room for the parts of a value or variable. */
static int reserve(parser *s, int n)
{
    if (n < 0 || n > MAX_POOL - s->pooled) { fail(s, "shader too large", MAX_POOL); s->pooled = 0; }
    s->pooled += n;
    return s->pooled - n;
}

/* Scalar c of a value; a scalar stands for all of them. */
static int comp(parser *s, uint32_t id, int c)
{
    const id_info *i = ref(s, id);
    if (i->k != K_VALUE || (i->width != 1 && c >= i->width)) { fail(s, "operand is not a supported value", id); return 0; }
    return s->pool[i->first + (i->width == 1 ? 0 : c)];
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
    int first = reserve(s, width);
    memcpy(s->pool + first, v, (size_t)width * sizeof *v);
    id_info *i = ref(s, id);
    i->k = K_VALUE;
    i->first = first;
    i->width = width;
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

static uint32_t type_word(parser *s, uint32_t type, int word)
{
    size_t def = ref(s, type)->def;
    return def ? s->w[def + word] : 0;
}

/* Dwords a type takes where nothing dictates its layout, which is also the
 * number of scalars in it. 0 if unsupported or too large. */
static uint32_t natural_size(parser *s, uint32_t type, int depth)
{
    unsigned op = type_op(s, type);
    size_t def = ref(s, type)->def;
    if (depth > 8) return 0;
    if (op == SpvOpTypeArray) {
        const id_info *length = ref(s, s->w[def + 3]);
        uint64_t size = (uint64_t)natural_size(s, s->w[def + 2], depth + 1) * (length->is_const ? length->literal : 0);
        return size <= IR_MAX_SHARED ? (uint32_t)size : 0;
    }
    if (op == SpvOpTypeMatrix) return natural_size(s, s->w[def + 2], depth + 1) * s->w[def + 3];
    if (op == SpvOpTypeStruct) {
        uint64_t sum = 0;
        for (uint32_t m = 2; m < s->w[def] >> 16; m++) {
            uint32_t size = natural_size(s, s->w[def + m], depth + 1);
            if (!size) return 0;
            sum += size;
        }
        return sum <= IR_MAX_SHARED ? (uint32_t)sum : 0;
    }
    return (uint32_t)width_of(s, type);
}

/* Scalars in a value of this type; 0 if it cannot be held in one. */
static int flat(parser *s, uint32_t type)
{
    uint32_t n = natural_size(s, type, 0);
    return n <= MAX_FLAT ? (int)n : 0;
}

/* Where a member of a struct starts, updating how it is laid out. */
static uint32_t member_offset(parser *s, uint32_t type, uint32_t member, shape *how)
{
    if (how->natural) {
        uint32_t before = 0;
        for (uint32_t m = 0; m < member; m++) before += natural_size(s, type_word(s, type, 2 + (int)m), 0);
        return before;
    }
    for (int i = 0; i < s->members; i++)
        if (s->member[i].type == type && s->member[i].member == member) {
            how->matrix_stride = s->member[i].matrix_stride;
            how->row_major = s->member[i].row_major;
            return s->member[i].offset / 4;
        }
    fail(s, "member without an offset", member);
    return 0;
}

/* One step down into an array, matrix or vector: the type found there and the
 * dwords between neighbours, 0 if type cannot be indexed. */
static uint32_t element_stride(parser *s, uint32_t type, shape *how, uint32_t *next)
{
    unsigned op = type_op(s, type);
    *next = type_word(s, type, 2);
    if (op == SpvOpTypeArray || op == SpvOpTypeRuntimeArray)
        return how->natural ? natural_size(s, *next, 0) : ref(s, type)->stride / 4;
    if (op == SpvOpTypeVector) {
        uint32_t step = how->step;
        how->step = 1;
        return step;
    }
    if (op != SpvOpTypeMatrix) return 0;
    if (how->natural) return natural_size(s, *next, 0);
    if (!how->row_major) return how->matrix_stride;
    how->step = how->matrix_stride;     /* a column's components are a row apart */
    return 1;
}

/* The dword offset of every scalar of a type, in the order values hold them. */
static void offsets(parser *s, uint32_t type, shape how, uint32_t base, uint32_t *out, int *n, int depth)
{
    unsigned op = type_op(s, type);
    size_t def = ref(s, type)->def;
    if (depth > 8 || s->failed) return;
    if (width_of(s, type) == 1) {
        if (*n < MAX_FLAT) out[(*n)++] = base;
        else fail(s, "value too large", MAX_FLAT);
        return;
    }
    if (op == SpvOpTypeStruct) {
        for (uint32_t m = 0; m + 2 < s->w[def] >> 16; m++) {
            shape member = how;
            uint32_t at = member_offset(s, type, m, &member);
            offsets(s, s->w[def + 2 + m], member, base + at, out, n, depth + 1);
        }
        return;
    }
    shape element = how;
    uint32_t next, stride = element_stride(s, type, &element, &next), count = 0;
    if (op == SpvOpTypeVector || op == SpvOpTypeMatrix) count = s->w[def + 3];
    else if (op == SpvOpTypeArray) count = ref(s, s->w[def + 3])->literal;
    if (!stride || !count || count > MAX_FLAT) { fail(s, "unsupported type in memory", type); return; }
    for (uint32_t i = 0; i < count; i++) offsets(s, next, element, base + i * stride, out, n, depth + 1);
}

static void pointer(parser *s, uint32_t id, int slot, int element, uint32_t type, shape how)
{
    define(s, id, K_PTR, element);
    ref(s, id)->slot = slot;
    ref(s, id)->type = (int)type;
    ref(s, id)->shape = how;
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

static int greatest_divisor(int a, int b)
{
    while (b) { int r = a % b; a = b; b = r; }
    return a;
}

/* An access chain into a local variable. */
static void variable_chain(parser *s, const uint32_t *w, unsigned len)
{
    const id_info base = *ref(s, w[3]);
    shape how = { 0, 1, 1, 0 };
    uint32_t type = (uint32_t)base.type, fixed = 0;
    int computed = base.k == K_PICKED ? base.val : -1, step = base.k == K_PICKED ? base.step : 0;

    for (unsigned k = 4; k < len && !s->failed; k++) {
        const id_info *index = ref(s, w[k]);
        if (type_op(s, type) == SpvOpTypeStruct) {
            if (!index->is_const || index->literal + 2 >= type_word(s, type, 0) >> 16) {
                fail(s, "unsupported member", w[3]);
                return;
            }
            fixed += member_offset(s, type, index->literal, &how);
            type = type_word(s, type, 2 + (int)index->literal);
            continue;
        }
        uint32_t next, stride = element_stride(s, type, &how, &next);
        if (!stride) { fail(s, "unsupported type in access chain", type); return; }
        if (index->is_const) {
            fixed += index->literal * stride;
        } else {
            int at = value(s, w[k]);
            if (stride != 1) at = emit(s, IR_MUL, at, constant(s, stride), 0, 0);
            computed = computed < 0 ? at : emit(s, IR_ADD, computed, at, 0, 0);
            step = greatest_divisor((int)stride, step);
        }
        type = next;
    }

    const int size = flat(s, type);
    id_info *i = ref(s, w[2]);
    if (computed < 0) {
        if (!size || fixed + (uint32_t)size > (uint32_t)base.width) { fail(s, "index out of range", w[3]); return; }
        i->k = K_VARIABLE, i->first = base.first + (int)fixed, i->width = size, i->type = (int)type;
        return;
    }
    if (fixed) computed = emit(s, IR_ADD, computed, constant(s, fixed), 0, 0);
    i->k = K_PICKED, i->val = computed, i->first = base.first, i->width = base.width, i->type = (int)type;
    i->step = step;
    i->origin = (int)(((base.k == K_PICKED ? (uint32_t)base.origin : 0) + fixed) % (uint32_t)step);
}

/* Walks an access chain through structs, arrays, matrices and vectors down to a
 * dword offset: a constant part and, if there is any, a computed one. */
static void access_chain(parser *s, const uint32_t *w, unsigned len)
{
    const id_info *base = ref(s, w[3]);
    const id_info *first = len > 4 ? ref(s, w[4]) : base;
    if (base->k == K_ID_VECTOR && len == 5 && first->is_const && first->literal < 3) {
        define(s, w[2], K_PTR_ID, base->val + (int)first->literal);
        return;
    }
    if (base->k == K_VARIABLE || base->k == K_PICKED) {
        variable_chain(s, w, len);
        return;
    }
    if (base->k != K_BUFFER && base->k != K_SHARED && base->k != K_PTR) {
        fail(s, "unsupported access chain", w[3]);
        return;
    }
    int slot = base->k == K_BUFFER ? base->val : base->k == K_SHARED ? IR_SHARED_BUFFER : base->slot;
    shape how = { 0, 1, slot == IR_SHARED_BUFFER, 0 };
    if (base->k == K_PTR) how = base->shape;
    int computed = base->k == K_PTR ? base->val : -1;
    uint32_t fixed = base->k == K_SHARED ? (uint32_t)base->val : 0;
    uint32_t type = (uint32_t)base->type;

    for (unsigned k = 4; k < len && !s->failed; k++) {
        const id_info *index = ref(s, w[k]);
        if (type_op(s, type) == SpvOpTypeStruct) {
            if (!index->is_const || index->literal + 2 >= type_word(s, type, 0) >> 16) {
                fail(s, "unsupported member", w[3]);
                return;
            }
            fixed += member_offset(s, type, index->literal, &how);
            type = type_word(s, type, 2 + (int)index->literal);
            continue;
        }
        uint32_t next, stride = element_stride(s, type, &how, &next);
        if (!stride) { fail(s, "unsupported type in access chain", type); return; }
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
    pointer(s, w[2], slot, element, type, how);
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

/* Where each scalar behind a memory pointer is. Returns their number, or 0. */
static int memory_parts(parser *s, uint32_t id, int *slot, int *element, uint32_t at[MAX_FLAT])
{
    const id_info *i = ref(s, id);
    shape how = { 0, 1, 1, 0 };
    int n = 0;
    if (i->k == K_PTR) how = i->shape;
    if (!element_of(s, id, slot, element)) return 0;
    offsets(s, (uint32_t)i->type, how, 0, at, &n, 0);
    return s->failed ? 0 : n;
}

static void load(parser *s, const uint32_t *w)
{
    const id_info *from = ref(s, w[3]);
    int n = flat(s, w[1]), r[MAX_FLAT], slot, element;
    uint32_t at[MAX_FLAT];
    if (!n) { fail(s, "value too large or of an unsupported type", w[3]); return; }
    if (from->k == K_VARIABLE) {        /* copies, as later stores must not change them */
        if (n > from->width) { fail(s, "unsupported load", w[3]); return; }
        for (int c = 0; c < n; c++) r[c] = emit(s, IR_OR, s->pool[from->first + c], s->pool[from->first + c], 0, 0);
    } else if (from->k == K_PICKED) {   /* one of the possible positions */
        const int *var = s->pool + from->first;
        if (from->origin + n > from->width) { fail(s, "unsupported load", w[3]); return; }
        for (int c = 0; c < n; c++) r[c] = emit(s, IR_OR, var[from->origin + c], var[from->origin + c], 0, 0);
        for (int j = from->origin + from->step; j + n <= from->width && !s->failed; j += from->step) {
            int here = op2(s, IR_IEQ, from->val, constant(s, (uint32_t)j));
            for (int c = 0; c < n; c++) r[c] = select_if(s, here, var[j + c], r[c]);
        }
    } else if (from->k == K_PTR_ID) {
        r[0] = invocation_id(s, from->val);
    } else if (from->k == K_ID_VECTOR) {
        for (int c = 0; c < n && c < 3; c++) r[c] = invocation_id(s, from->val + c);
    } else if (from->k == K_LOCAL_INDEX) {
        r[0] = local_index(s);
    } else {
        if (memory_parts(s, w[3], &slot, &element, at) != n) { fail(s, "unsupported load", w[3]); return; }
        for (int c = 0; c < n; c++)
            r[c] = emit(s, IR_LOAD, element_plus(s, element, (int)at[c]), 0, 0, (uint32_t)slot);
    }
    define_vector(s, w[2], n, r);
}

static void store(parser *s, const uint32_t *w)
{
    const id_info *to = ref(s, w[1]);
    int n = ref(s, w[2])->width, slot, element;
    uint32_t at[MAX_FLAT];
    if (ref(s, w[2])->k != K_VALUE || n < 1) { fail(s, "unsupported stored value", w[2]); return; }
    if (to->k == K_VARIABLE) {
        if (n > to->width) { fail(s, "unsupported store", w[1]); return; }
        for (int c = 0; c < n; c++) emit(s, IR_STORE, s->pool[to->first + c], comp(s, w[2], c), 0, 0);
    } else if (to->k == K_PICKED) {
        for (int j = to->origin; j + n <= to->width && !s->failed; j += to->step) {
            int here = op2(s, IR_IEQ, to->val, constant(s, (uint32_t)j));
            for (int c = 0; c < n; c++) {
                int var = s->pool[to->first + j + c];
                emit(s, IR_STORE, var, select_if(s, here, comp(s, w[2], c), var), 0, 0);
            }
        }
    } else {
        if (memory_parts(s, w[1], &slot, &element, at) != n) { fail(s, "unsupported store", w[1]); return; }
        for (int c = 0; c < n; c++)
            emit(s, IR_WRITE, element_plus(s, element, (int)at[c]), comp(s, w[2], c), 0, (uint32_t)slot);
    }
}

/* The scalar position of a member or element inside a value of a type, following
 * literal indices. */
static int part_offset(parser *s, uint32_t type, const uint32_t *index, unsigned n)
{
    int at = 0;
    for (unsigned k = 0; k < n && !s->failed; k++) {
        if (type_op(s, type) == SpvOpTypeStruct) {
            if (index[k] + 2 >= type_word(s, type, 0) >> 16) { fail(s, "unsupported composite", type); return 0; }
            for (uint32_t m = 0; m < index[k]; m++) at += flat(s, type_word(s, type, 2 + (int)m));
            type = type_word(s, type, 2 + (int)index[k]);
        } else {
            type = type_word(s, type, 2);
            at += flat(s, type) * (int)index[k];
        }
    }
    return at;
}

/* The products of matrices, stored column after column. */
static int matrix_instruction(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
    int r[16], n = flat(s, w[1]), a[16], b[16];
    if (op != SpvOpTranspose && op != SpvOpVectorTimesMatrix && op != SpvOpMatrixTimesVector &&
        op != SpvOpMatrixTimesMatrix && op != SpvOpOuterProduct)
        return 0;
    int na = ref(s, w[3])->width, nb = len > 4 ? ref(s, w[4])->width : 0;
    if (n < 1 || n > 16 || na < 1 || na > 16 || nb > 16) { fail(s, "unsupported matrix operation", op); return 1; }
    for (int c = 0; c < na; c++) a[c] = comp(s, w[3], c);
    for (int c = 0; c < nb; c++) b[c] = comp(s, w[4], c);

    if (op == SpvOpTranspose) {
        int columns = (int)type_word(s, w[1], 3), rows = n / columns;
        for (int c = 0; c < columns; c++)
            for (int k = 0; k < rows; k++) r[c * rows + k] = a[k * columns + c];
    } else if (op == SpvOpOuterProduct) {
        for (int c = 0; c < nb; c++)
            for (int k = 0; k < na; k++) r[c * na + k] = op2(s, IR_FMUL, a[k], b[c]);
    } else if (op == SpvOpVectorTimesMatrix) {
        for (int c = 0; c < n; c++) r[c] = dot(s, a, b + c * na, na);
    } else {
        /* rows of the result, and the size shared by the two operands */
        int rows = op == SpvOpMatrixTimesVector ? n : flat(s, type_word(s, w[1], 2));
        int inner = na / (rows ? rows : 1), columns = n / (rows ? rows : 1);
        if (!rows || !inner || (op == SpvOpMatrixTimesMatrix && columns * inner != nb)) {
            fail(s, "unsupported matrix operation", op);
            return 1;
        }
        for (int c = 0; c < columns; c++)
            for (int k = 0; k < rows; k++) {
                int sum = op2(s, IR_FMUL, a[k], b[c * inner]);
                for (int m = 1; m < inner; m++)
                    sum = op2(s, IR_FADD, sum, op2(s, IR_FMUL, a[m * rows + k], b[c * inner + m]));
                r[c * rows + k] = sum;
            }
    }
    define_vector(s, w[2], n, r);
    return 1;
}

/* Instructions that take values apart, put them together or reduce them.
 * Returns nonzero if op is one. */
static int vector_instruction(parser *s, unsigned op, const uint32_t *w, unsigned len)
{
    int r[MAX_FLAT], n = 0;
    switch (op) {
    case SpvOpCompositeConstruct:
        for (unsigned k = 3; k < len; k++) {
            int m = ref(s, w[k])->width;
            if (m < 1 || n + m > MAX_FLAT) { fail(s, "unsupported composite", w[k]); return 1; }
            for (int c = 0; c < m; c++) r[n++] = comp(s, w[k], c);
        }
        break;
    case SpvOpCompositeExtract: {
        n = flat(s, w[1]);
        int at = part_offset(s, (uint32_t)ref(s, w[3])->type, w + 4, len - 4);
        if (!n || at + n > ref(s, w[3])->width) { fail(s, "unsupported composite", w[3]); return 1; }
        for (int c = 0; c < n; c++) r[c] = comp(s, w[3], at + c);
        break;
    }
    case SpvOpCompositeInsert: {
        if (len < 6) { fail(s, "truncated instruction", op); return 1; }
        n = flat(s, w[1]);
        int m = ref(s, w[3])->width, at = part_offset(s, w[1], w + 5, len - 5);
        if (!n || m < 1 || at + m > n) { fail(s, "unsupported composite", w[4]); return 1; }
        for (int c = 0; c < n; c++) r[c] = c >= at && c < at + m ? comp(s, w[3], c - at) : comp(s, w[4], c);
        break;
    }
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
        for (int c = 0; c < m && c < 4; c++) {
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
        for (int c = 0; c < n && c < MAX_FLAT; c++) r[c] = comp(s, w[3], c);
        break;
    case SpvOpUndef:
        n = flat(s, w[1]);
        for (int c = 0; c < n; c++) r[c] = s->zero;
        break;
    case SpvOpDot: {
        int m = len == 5 ? ref(s, w[3])->width : 0, a[4], b[4];
        if (m < 2 || m > 4) { fail(s, "unsupported dot", op); return 1; }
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
        return matrix_instruction(s, op, w, len);
    }
    if (n < 1) fail(s, "unsupported composite", op);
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
    case SpvOpMatrixTimesScalar:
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

/* A local or private variable: one IR_VAR for each of its scalars. */
static void variable(parser *s, const uint32_t *w, unsigned len)
{
    uint32_t type = (uint32_t)ref(s, w[1])->pointee;
    int n = flat(s, type);
    if (!n) { fail(s, "local variable too large or of an unsupported type", w[2]); return; }
    int first = reserve(s, n);
    for (int c = 0; c < n; c++) s->pool[first + c] = emit(s, IR_VAR, len >= 5 ? comp(s, w[4], c) : s->zero, 0, 0, 0);
    id_info *i = ref(s, w[2]);
    i->k = K_VARIABLE, i->first = first, i->width = n, i->type = (int)type;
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
            int r[MAX_FLAT];
            for (int c = 0; c < s->phi[i].width; c++)
                r[c] = emit(s, IR_OR, s->pool[s->phi[i].var + c], s->pool[s->phi[i].var + c], 0, 0);
            define_vector(s, w[2], s->phi[i].width, r);
        }
        return;
    case SpvOpVariable:
        NEED(4);
        variable(s, w, len);
        return;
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

    /* result = f(operands), one scalar at a time */
    NEED(4);
    if (vector_instruction(s, op, w, len)) return;
    int n = flat(s, w[1]), r[MAX_FLAT];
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
                for (int c = 0; c < s->phi[i].width; c++)
                    emit(s, IR_STORE, s->pool[s->phi[i].var + c], comp(s, w[k], c), 0, 0);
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

/* Continues the enclosing loop where condition is true. */
static void continue_if(parser *s, int condition)
{
    if (s->loop.continued >= 0) {                   /* out of the switch first */
        emit(s, IR_STORE, s->loop.continued, condition, 0, 0);
        emit(s, IR_BREAK_IF, condition, 0, 0, 0);
    } else if (s->loop.wrapped) {
        emit(s, IR_BREAK_IF, condition, 0, 0, 0);
    } else {
        s->loop.retry = 1;                          /* translate the loop again */
    }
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
    const breakable outer = s->loop;
    const int start = s->p->count;
    int wrapped = 0;

    s->frame.loops++;
    for (;;) {
        s->p->count = start;
        s->loop.header = header;
        s->loop.continue_target = continue_target != header ? continue_target : 0;
        s->loop.wrapped = wrapped;
        s->loop.retry = 0;
        s->loop.continued = -1;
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
    s->loop = outer;
    if (s->frame.returned >= 0) break_if(s, s->frame.returned);     /* returned from inside */
}

/* OpSwitch: the cases in the order of their blocks, so that one can fall into
 * the next; falling is remembered in a variable. */
static void switch_region(parser *s, const uint32_t *w, unsigned len, uint32_t merge)
{
    enum { MAX_CASES = 64 };
    uint32_t label[MAX_CASES];
    int labels = 0;
    const int selector = value(s, w[1]);
    const uint32_t otherwise = w[2];

    for (unsigned k = 2; k < len; k += 2) {                  /* default at 2, then (literal, label) */
        uint32_t target = w[k];
        int at = 0;
        if (target == merge) continue;
        while (at < labels && label[at] != target) at++;
        if (at < labels) continue;
        if (labels == MAX_CASES) { fail(s, "too many cases", MAX_CASES); return; }
        for (at = labels++; at > 0 && label_offset(s, label[at - 1]) > label_offset(s, target); at--)
            label[at] = label[at - 1];
        label[at] = target;
    }

    /* which cases the selector names, for the default */
    int any = s->zero;
    for (unsigned k = 3; k + 1 < len; k += 2)
        any = either(s, any, op2(s, IR_IEQ, selector, constant(s, w[k])));

    const breakable outer = s->loop;
    const int fell = emit(s, IR_VAR, s->zero, 0, 0, 0);
    const int continued = emit(s, IR_VAR, s->zero, 0, 0, 0);
    emit(s, IR_STORE, fell, s->zero, 0, 0);
    emit(s, IR_STORE, continued, s->zero, 0, 0);
    s->loop.broke = -1;
    s->loop.header = 0;
    s->loop.continued = outer.continue_target ? continued : -1;
    s->frame.loops++;
    emit(s, IR_LOOP, 0, 0, 0, 0);
    for (int n = 0; n < labels && !s->failed; n++) {
        int take = either(s, fell, label[n] == otherwise ? invert(s, any) : s->zero);
        for (unsigned k = 3; k + 1 < len; k += 2)
            if (w[k + 1] == label[n]) take = either(s, take, op2(s, IR_IEQ, selector, constant(s, w[k])));
        emit(s, IR_IF, take, 0, 0, 0);
        emit(s, IR_STORE, fell, constant(s, ~0u), 0, 0);
        region(s, label[n], n + 1 < labels ? label[n + 1] : merge, merge, outer.header);
        emit(s, IR_ENDIF, 0, 0, 0, 0);
    }
    emit(s, IR_BREAK_IF, constant(s, ~0u), 0, 0, 0);
    emit(s, IR_ENDLOOP, 0, 0, 0, 0);
    s->frame.loops--;
    s->loop = outer;
    if (s->frame.returned >= 0) break_if(s, s->frame.returned);
    if (outer.continue_target) continue_if(s, continued);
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
            if (op == SpvOpBranch || op == SpvOpBranchConditional || op == SpvOpSwitch) feed_phis(s, label);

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
                    continue_if(s, constant(s, ~0u));       /* a continue statement */
                    s->depth--;
                    return;
                }
                label = w[1];
                next_block = 1;
            } else if (op == SpvOpSwitch && len >= 3 && merge) {
                switch_region(s, w, len, merge);
                label = merge;
                if (label == stop) { s->depth--; return; }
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
                        emit(s, IR_STORE, s->pool[s->frame.result + c], comp(s, w[1], c), 0, 0);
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
                if (len >= 3 && op != SpvOpStore && op != SpvOpAtomicStore && op != SpvOpControlBarrier &&
                    op != SpvOpMemoryBarrier && op != SpvOpLine && ref(s, w[2])->k == K_VALUE)
                    ref(s, w[2])->type = (int)w[1];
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
    s->loop = (breakable){ -1, 0, 0, -1, 0, 0 };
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

    const int width = flat(s, w[1]);                       /* 0 for void */
    const int result = reserve(s, width);
    for (int c = 0; c < width; c++) s->pool[result + c] = emit(s, IR_VAR, s->zero, 0, 0, 0);

    const breakable outer = s->loop;
    const int outer_result = s->frame.result, outer_width = s->frame.width, outer_wrapped = s->frame.wrapped,
              outer_returned = s->frame.returned, outer_loops = s->frame.loops;
    s->frame.result = result;
    s->frame.width = width;

    function_body(s, def);

    s->frame.result = outer_result;
    s->frame.width = outer_width, s->frame.wrapped = outer_wrapped;
    s->frame.returned = outer_returned, s->frame.loops = outer_loops;
    s->loop = outer;
    if (width) {
        int copy[MAX_FLAT];
        for (int c = 0; c < width; c++) copy[c] = emit(s, IR_OR, s->pool[result + c], s->pool[result + c], 0, 0);
        define_vector(s, w[2], width, copy);
        ref(s, w[2])->type = (int)w[1];
    }
}

/* Declarations: constants, decorations, global variables, functions, labels.
 * Returns the entry point's OpFunction. */
static size_t declarations(parser *s)
{
    size_t entry = 0;
    uint32_t shared = 0;
    static size_t constants[MAX_CONSTANTS];        /* where they are declared */
    static size_t privates[MAX_CONSTANTS];
    int nprivates = 0;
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
                 ((op == SpvOpTypeVector || op == SpvOpTypeArray || op == SpvOpTypeMatrix) && len >= 4))
            ref(s, w[1])->def = at;
        else if (op == SpvOpTypePointer && len >= 4)
            ref(s, w[1])->pointee = (int)w[3];
        else if (op == SpvOpMemberDecorate && len >= 4 &&
                 (w[3] == SpvDecorationOffset || w[3] == SpvDecorationMatrixStride || w[3] == SpvDecorationRowMajor)) {
            int m = 0;
            while (m < s->members && (s->member[m].type != w[1] || s->member[m].member != w[2])) m++;
            if (m == MAX_MEMBERS) fail(s, "too many block members", MAX_MEMBERS);
            else {
                if (m == s->members) s->member[s->members++].type = w[1];
                s->member[m].member = w[2];
                if (w[3] == SpvDecorationRowMajor) s->member[m].row_major = 1;
                else if (len >= 5 && w[3] == SpvDecorationOffset) s->member[m].offset = w[4];
                else if (len >= 5) s->member[m].matrix_stride = w[4] / 4;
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
            if (storage == SpvStorageClassPrivate) {
                if (nprivates < MAX_CONSTANTS) privates[nprivates++] = at;
                else fail(s, "too many global variables", MAX_CONSTANTS);
            }
            else if (storage == SpvStorageClassWorkgroup) {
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
        /* composites too large to be values stay undefined and fail if used */
        int n = flat(s, w[1]), r[MAX_FLAT], filled = 0;
        if (!n) continue;
        if (op == SpvOpConstantComposite)
            for (unsigned k = 3; k < len; k++) {
                int m = ref(s, w[k])->k == K_VALUE ? ref(s, w[k])->width : 0;
                for (int c = 0; c < m && filled < n; c++) r[filled++] = comp(s, w[k], c);
            }
        else
            while (filled < n) r[filled++] = s->zero;
        if (filled != n) continue;
        define_vector(s, w[2], n, r);
        ref(s, w[2])->type = (int)w[1];
    }
    for (int i = 0; i < nprivates; i++)
        variable(s, s->w + privates[i], s->w[privates[i]] >> 16);
    for (int i = 0; i < s->phis; i++) {
        const uint32_t *w = s->w + s->phi[i].at;
        s->phi[i].width = flat(s, w[1]);
        if (!s->phi[i].width) fail(s, "unsupported phi", w[2]);
        s->phi[i].var = reserve(s, s->phi[i].width);
        for (int c = 0; c < s->phi[i].width; c++) s->pool[s->phi[i].var + c] = emit(s, IR_VAR, s->zero, 0, 0, 0);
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

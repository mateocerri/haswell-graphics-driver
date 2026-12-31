/* The cases of ir_resume's switch, for the instructions that do not wait. */
        case IR_ID:     v[n] = ids[i->imm]; break;
        case IR_CONST:  v[n] = i->imm; break;
        case IR_ADD:    v[n] = a + b; break;
        case IR_AND:    v[n] = a & b; break;
        case IR_OR:     v[n] = a | b; break;
        case IR_XOR:    v[n] = a ^ b; break;
        case IR_SHL:    v[n] = a << (b & 31); break;
        case IR_SHR:    v[n] = a >> (b & 31); break;
        case IR_MUL:    v[n] = a * b; break;
        case IR_ULT:    v[n] = a < b ? ~0u : 0; break;
        case IR_IEQ:    v[n] = a == b ? ~0u : 0; break;
        case IR_SELECT: v[n] = c ? a : b; break;
        case IR_FADD:   v[n] = ir_from_float(ir_to_float(a) + ir_to_float(b)); break;
        case IR_FMUL:   v[n] = ir_from_float(ir_to_float(a) * ir_to_float(b)); break;
        case IR_U2F:    v[n] = ir_from_float((float)a); break;
        case IR_I2F:    v[n] = ir_from_float((float)(int32_t)a); break;
        case IR_F2U:    v[n] = ir_float_to_uint(ir_to_float(a)); break;
        case IR_F2I:    v[n] = ir_float_to_int(ir_to_float(a)); break;
        case IR_FLT:    v[n] = ir_to_float(a) < ir_to_float(b) ? ~0u : 0; break;
        case IR_FEQ:    v[n] = ir_to_float(a) == ir_to_float(b) ? ~0u : 0; break;
        case IR_UDIV:   v[n] = b ? a / b : ~0u; break;
        case IR_UREM:   v[n] = b ? a % b : ~0u; break;
#define F(x) ir_from_float(x)
        case IR_FLOOR:  v[n] = F(floorf(ir_to_float(a))); break;
        case IR_TRUNC:  v[n] = F(truncf(ir_to_float(a))); break;
        case IR_ROUND:  v[n] = F(rintf(ir_to_float(a))); break;
        case IR_FRACT:  v[n] = F(ir_to_float(a) - floorf(ir_to_float(a))); break;
        case IR_SQRT:   v[n] = F(sqrtf(ir_to_float(a))); break;
        case IR_RSQ:    v[n] = F(1.0f / sqrtf(ir_to_float(a))); break;
        case IR_INV:    v[n] = F(1.0f / ir_to_float(a)); break;
        case IR_LOG2:   v[n] = F(log2f(ir_to_float(a))); break;
        case IR_EXP2:   v[n] = F(exp2f(ir_to_float(a))); break;
        case IR_SIN:    v[n] = F(sinf(ir_to_float(a))); break;
        case IR_COS:    v[n] = F(cosf(ir_to_float(a))); break;
        case IR_POW:    v[n] = F(powf(ir_to_float(a), ir_to_float(b))); break;
#undef F
        case IR_LOAD:
            element = ir_element(memory, i->imm, a);
            v[n] = element ? *element : 0;
            break;
        case IR_ATOMIC:
        case IR_CMPXCHG:
            element = ir_element(memory, i->imm & 0xFF, a);
            v[n] = element ? *element : 0;
            if (element && i->op == IR_ATOMIC) *element = ir_atomic(i->imm >> 8, *element, b);
            else if (element && *element == c) *element = b;
            break;
        case IR_WRITE:
            element = ir_element(memory, i->imm, a);
            if (element) *element = b;
            break;
        case IR_VAR:    v[n] = a; break;
        case IR_STORE:  v[i->a] = b; break;
        case IR_IF:
            if (!a) n = ir_block_end(p, n + 1);         /* lands on ELSE or ENDIF */
            break;
        case IR_ELSE:   n = ir_block_end(p, n + 1); break;
        case IR_ENDIF:  break;
        case IR_LOOP:   s->loop[s->depth++] = n; break;
        case IR_BREAK_IF:
            if (a) {                                    /* go to this loop's ENDLOOP */
                int end = s->loop[s->depth - 1] + 1;
                while (p->inst[end = ir_block_end(p, end)].op != IR_ENDLOOP) end++;
                n = end;
                s->depth--;
            }
            break;
        case IR_ENDLOOP:
            if (++s->iterations < IR_LOOP_LIMIT) n = s->loop[s->depth - 1];
            break;

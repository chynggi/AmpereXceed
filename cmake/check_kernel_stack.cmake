# cmake/check_kernel_stack.cmake
# Automated build-time & CTest `cuobjdump -res-usage` kernel stack-frame ratchet gate.
# Verifies every compiled CUDA kernel in a binary has STACK <= MAX_STACK (default 0)
# unless explicitly bounded in the shared allowlist JSON (`scripts/ptxas_spill_allowlist.json`).
#
# Provenance: Build-time `cuobjdump -res-usage` STACK:0 ratchet gate pattern inspired by
# Basalt (MIT); see THIRD_PARTY_NOTICES.md.
#
# Usage:
#   cmake -DBINARY=<path/to/vx> [-DCUOBJDUMP=<path/to/cuobjdump>] \
#         [-DALLOWLIST=<path/to/ptxas_spill_allowlist.json>] [-DMAX_STACK=0] \
#         -P cmake/check_kernel_stack.cmake
#   Offline selftest:
#   cmake -DSELFTEST=ON -DALLOWLIST=<path/to/ptxas_spill_allowlist.json> \
#         -P cmake/check_kernel_stack.cmake

if(NOT DEFINED MAX_STACK)
  set(MAX_STACK 0)
endif()

if(NOT DEFINED EXPECT_FAIL)
  set(EXPECT_FAIL OFF)
endif()

if(NOT DEFINED SELFTEST)
  set(SELFTEST OFF)
endif()

if(NOT DEFINED FILTER_REGEX)
  set(FILTER_REGEX "")
endif()

# Normalize anonymous-namespace hash suffixes identically to scripts/audit_ptxas_spills.py:
#   _ZN2vx3gpu47_GLOBAL__N__9fda9eeb_14_tpep_pf_ops_cu_5640029421fooEv
#     -> _ZN2vx3gpu_GLOBAL__N__14_tpep_pf_ops_cu21fooEv
function(vx_normalize_symbol in_sym out_var)
  set(_s "${in_sym}")
  set(_out "")
  string(LENGTH "${_s}" _n)
  set(_pos 0)
  while(_pos LESS _n)
    string(SUBSTRING "${_s}" ${_pos} -1 _tail)
    string(FIND "${_tail}" "_GLOBAL__N__" _rel)
    if(_rel EQUAL -1)
      string(APPEND _out "${_tail}")
      break()
    endif()
    math(EXPR _body_start "${_pos} + ${_rel}")
    # Collect contiguous digits immediately preceding _GLOBAL__N__
    set(_d_start ${_body_start})
    while(_d_start GREATER _pos)
      math(EXPR _prev "${_d_start} - 1")
      string(SUBSTRING "${_s}" ${_prev} 1 _ch)
      if(_ch MATCHES "^[0-9]$")
        set(_d_start ${_prev})
      else()
        break()
      endif()
    endwhile()
    math(EXPR _d_len "${_body_start} - ${_d_start}")
    set(_matched FALSE)
    foreach(_k IN ITEMS 2 3 4)
      if(_k GREATER _d_len)
        continue()
      endif()
      math(EXPR _num_start "${_body_start} - ${_k}")
      string(SUBSTRING "${_s}" ${_num_start} ${_k} _seg_str)
      string(REGEX REPLACE "^0+([0-9]+)$" "\\1" _seg_len "${_seg_str}")
      math(EXPR _body_end "${_body_start} + ${_seg_len}")
      if(NOT _body_end GREATER _n)
        string(SUBSTRING "${_s}" ${_body_start} ${_seg_len} _body)
        if(_body MATCHES "^_GLOBAL__N__[0-9a-fA-F]+_([0-9]+_[A-Za-z0-9_]+)_[0-9a-fA-F]+$")
          set(_clean_inner "${CMAKE_MATCH_1}")
          math(EXPR _pfx_len "${_num_start} - ${_pos}")
          if(_pfx_len GREATER 0)
            string(SUBSTRING "${_s}" ${_pos} ${_pfx_len} _pfx)
            string(APPEND _out "${_pfx}")
          endif()
          string(APPEND _out "_GLOBAL__N__${_clean_inner}")
          set(_pos ${_body_end})
          set(_matched TRUE)
          break()
        endif()
      endif()
    endforeach()
    if(NOT _matched)
      math(EXPR _adv "${_rel} + 12")
      string(SUBSTRING "${_s}" ${_pos} ${_adv} _chunk)
      string(APPEND _out "${_chunk}")
      math(EXPR _pos "${_pos} + ${_adv}")
    endif()
  endwhile()
  set(${out_var} "${_out}" PARENT_SCOPE)
endfunction()

# Query allowlist max_stack_frame for key "<arch>::<normalized_symbol>".
function(vx_query_allowlist allow_json has_allowlist arch sym out_found out_cap)
  set(${out_found} FALSE PARENT_SCOPE)
  set(${out_cap} 0 PARENT_SCOPE)
  if(NOT has_allowlist)
    return()
  endif()
  vx_normalize_symbol("${sym}" _norm)
  set(_key "${arch}::${_norm}")
  string(JSON _val ERROR_VARIABLE _jerr GET "${allow_json}" "allowlist" "${_key}" "max_stack_frame")
  if(NOT _jerr)
    set(${out_found} TRUE PARENT_SCOPE)
    set(${out_cap} "${_val}" PARENT_SCOPE)
  endif()
endfunction()

function(vx_audit_res_usage res_text allow_json has_allowlist max_stack filter_regex out_checked out_arches out_allow_cnt out_max_obs out_violations)
  string(REPLACE ";" "__VX_SEMI__" _res_safe "${res_text}")
  string(REGEX REPLACE "\r?\n" ";" _lines "${_res_safe}")

  set(_cur_arch "sm_unknown")
  set(_cur_fn "")
  set(_checked_count 0)
  set(_allowlisted_count 0)
  set(_max_observed_stack 0)
  set(_arches_seen "")
  set(_violations "")

  foreach(_raw_line IN LISTS _lines)
    string(REPLACE "__VX_SEMI__" ";" _line "${_raw_line}")

    if(_line MATCHES "arch[ \t]*=[ \t]*(sm_[0-9]+[a-z]?)")
      set(_cur_arch "${CMAKE_MATCH_1}")
      list(FIND _arches_seen "${_cur_arch}" _aidx)
      if(_aidx EQUAL -1)
        list(APPEND _arches_seen "${_cur_arch}")
      endif()
      continue()
    endif()

    if(_line MATCHES "^[ \t]*Function[ \t]+([^ \t:]+):")
      set(_cur_fn "${CMAKE_MATCH_1}")
      continue()
    endif()

    if(_line MATCHES "STACK:([0-9]+)")
      set(_stack "${CMAKE_MATCH_1}")
      if(_cur_fn STREQUAL "")
        continue()
      endif()
      if(NOT "${filter_regex}" STREQUAL "" AND NOT _cur_fn MATCHES "${filter_regex}")
        set(_cur_fn "")
        continue()
      endif()
      math(EXPR _checked_count "${_checked_count} + 1")
      if(_stack GREATER _max_observed_stack)
        set(_max_observed_stack "${_stack}")
      endif()

      if(_stack GREATER max_stack)
        vx_query_allowlist("${allow_json}" "${has_allowlist}" "${_cur_arch}" "${_cur_fn}" _is_allowed _allow_cap)
        if(_is_allowed AND NOT _stack GREATER _allow_cap)
          math(EXPR _allowlisted_count "${_allowlisted_count} + 1")
        else()
          if(_is_allowed)
            list(APPEND _violations "${_cur_arch}::${_cur_fn} STACK=${_stack} > allowlist max_stack_frame=${_allow_cap}")
          else()
            list(APPEND _violations "${_cur_arch}::${_cur_fn} STACK=${_stack} > MAX_STACK=${max_stack} (not allowlisted)")
          endif()
        endif()
      endif()
      set(_cur_fn "")
    endif()
  endforeach()

  list(LENGTH _arches_seen _n_arches)
  set(${out_checked} "${_checked_count}" PARENT_SCOPE)
  set(${out_arches} "${_n_arches}" PARENT_SCOPE)
  set(${out_allow_cnt} "${_allowlisted_count}" PARENT_SCOPE)
  set(${out_max_obs} "${_max_observed_stack}" PARENT_SCOPE)
  set(${out_violations} "${_violations}" PARENT_SCOPE)
endfunction()

# Load optional JSON allowlist (single source of truth shared with scripts/audit_ptxas_spills.py)
set(_has_allowlist FALSE)
set(_allow_json "")
if(DEFINED ALLOWLIST AND NOT "${ALLOWLIST}" STREQUAL "")
  if(NOT EXISTS "${ALLOWLIST}")
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] Allowlist file not found: ${ALLOWLIST}")
  endif()
  file(READ "${ALLOWLIST}" _allow_json)
  set(_has_allowlist TRUE)
endif()

if(SELFTEST)
  # 1) Symbol normalization parity check
  vx_normalize_symbol("_ZN2vx3gpu47_GLOBAL__N__9fda9eeb_14_tpep_pf_ops_cu_5640029421pf_gemm_q8s_up_kernelILb0ELi256EEEvNS_4kern10PfGemmArgsE" _n1)
  if(NOT _n1 STREQUAL "_ZN2vx3gpu_GLOBAL__N__14_tpep_pf_ops_cu21pf_gemm_q8s_up_kernelILb0ELi256EEEvNS_4kern10PfGemmArgsE")
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] Selftest normalization mismatch: got '${_n1}'")
  endif()

  # 2) Clean + allowlisted log must pass with 0 violations
  set(_log_ok "
Fatbin elf code:
================
arch = sm_70
code version = [1,7]
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:16
 Function _ZN2vx6clean0Ev:
  REG:48 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:380 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN2vx3gpu47_GLOBAL__N__9fda9eeb_14_tpep_pf_ops_cu_5640029421pf_gemm_q8s_up_kernelILb0ELi256EEEvNS_4kern10PfGemmArgsE:
  REG:128 STACK:24 SHARED:16384 LOCAL:0 CONSTANT[0]:380 TEXTURE:0 SURFACE:0 SAMPLER:0
")
  vx_audit_res_usage("${_log_ok}" "${_allow_json}" "${_has_allowlist}" 0 "" _c1 _a1 _al1 _m1 _v1)
  list(LENGTH _v1 _nv1)
  if(NOT _c1 EQUAL 2 OR NOT _nv1 EQUAL 0)
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] Selftest clean+allowlisted case failed: checked=${_c1}, violations=${_v1}")
  endif()

  # 3) Unallowlisted STACK:16 AND allowlisted overflow STACK:32 > 24 must BOTH be caught!
  set(_log_bad "
Fatbin elf code:
================
arch = sm_70
Resource usage:
 Function _ZN2vx13bad_regressionEv:
  REG:96 STACK:16 SHARED:0 LOCAL:0
 Function _ZN2vx3gpu47_GLOBAL__N__9fda9eeb_14_tpep_pf_ops_cu_5640029421pf_gemm_q8s_up_kernelILb0ELi256EEEvNS_4kern10PfGemmArgsE:
  REG:128 STACK:32 SHARED:16384 LOCAL:0
")
  vx_audit_res_usage("${_log_bad}" "${_allow_json}" "${_has_allowlist}" 0 "" _c2 _a2 _al2 _m2 _v2)
  list(LENGTH _v2 _nv2)
  if(NOT _c2 EQUAL 2 OR NOT _nv2 EQUAL 2)
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] Selftest regression detection failed: expected 2 violations, got ${_nv2} (${_v2})")
  endif()

  # 4) FILTER_REGEX scopes strict STACK:0 audit cleanly to targeted kernel families
  vx_audit_res_usage("${_log_bad}" "" FALSE 0 "bad_regression" _c3 _a3 _al3 _m3 _v3)
  list(LENGTH _v3 _nv3)
  if(NOT _c3 EQUAL 1 OR NOT _nv3 EQUAL 1)
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] Selftest FILTER_REGEX check failed: checked=${_c3}, violations=${_nv3}")
  endif()

  message(STATUS "[vx-kernel-stack-ratchet] SELFTEST PASS (normalization + clean/allowlisted pass + unallowlisted/cap-exceeded + FILTER_REGEX ratchet catch)")
  return()
endif()

set(_res_text "")
if(DEFINED SYNTHETIC_LOG AND NOT "${SYNTHETIC_LOG}" STREQUAL "")
  if(NOT EXISTS "${SYNTHETIC_LOG}")
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] SYNTHETIC_LOG not found: ${SYNTHETIC_LOG}")
  endif()
  file(READ "${SYNTHETIC_LOG}" _res_text)
else()
  if(NOT DEFINED BINARY OR "${BINARY}" STREQUAL "")
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] Either -DBINARY=<path>, -DSYNTHETIC_LOG=<path>, or -DSELFTEST=ON is required")
  endif()
  if(NOT EXISTS "${BINARY}")
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] Binary not found: ${BINARY}")
  endif()
  if(NOT DEFINED CUOBJDUMP OR "${CUOBJDUMP}" STREQUAL "")
    find_program(CUOBJDUMP NAMES cuobjdump HINTS "$ENV{CUDA_PATH}/bin" "/usr/local/cuda/bin")
  endif()
  if(NOT CUOBJDUMP OR NOT EXISTS "${CUOBJDUMP}")
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] cuobjdump executable not found (pass -DCUOBJDUMP=<path>)")
  endif()
  execute_process(
    COMMAND "${CUOBJDUMP}" -res-usage "${BINARY}"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _res_text
    ERROR_VARIABLE _err_text
  )
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] cuobjdump -res-usage failed (rc=${_rc}): ${_err_text}")
  endif()
endif()

vx_audit_res_usage("${_res_text}" "${_allow_json}" "${_has_allowlist}" "${MAX_STACK}" "${FILTER_REGEX}"
  _checked_count _n_arches _allowlisted_count _max_observed_stack _violations)
list(LENGTH _violations _n_viol)

if(_checked_count EQUAL 0)
  message(FATAL_ERROR "[vx-kernel-stack-ratchet] Found 0 CUDA kernels with STACK usage in input")
endif()

if(EXPECT_FAIL)
  if(_n_viol EQUAL 0)
    message(FATAL_ERROR "[vx-kernel-stack-ratchet] EXPECT_FAIL=ON but 0 violations were detected across ${_checked_count} kernels!")
  endif()
  message(STATUS "[vx-kernel-stack-ratchet] PASS (expected failure triggered: ${_n_viol} violation(s) caught across ${_checked_count} kernels)")
  return()
endif()

if(_n_viol GREATER 0)
  message(STATUS "[vx-kernel-stack-ratchet] FAIL: ${_n_viol} stack-frame ratchet violation(s) across ${_checked_count} kernels:")
  foreach(_v IN LISTS _violations)
    message(STATUS "  VIOLATION: ${_v}")
  endforeach()
  message(FATAL_ERROR "[vx-kernel-stack-ratchet] Build/CI gate failed: ${_n_viol} kernel(s) exceeded stack-frame ratchet")
endif()

message(STATUS "[vx-kernel-stack-ratchet] PASS: checked ${_checked_count} kernels across ${_n_arches} arch(es) (0 violations, ${_allowlisted_count} allowlisted, max_observed_stack=${_max_observed_stack})")

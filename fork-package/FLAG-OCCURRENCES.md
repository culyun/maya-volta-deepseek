# Setting and symbol occurrences

DS4, STRATA and MAYA names in lines the patch adds (`156434c8`), compile-time names and comments included. Meanings are in [`FEATURE-FLAGS.md`](FEATURE-FLAGS.md).

| Name | Added at |
|---|---|
| `DS4_AR_POST` | [src/ds4/ds4_kernels.cu:4131](../src/ds4/ds4_kernels.cu#L4131), [src/ds4/ds4_kernels.cuh:607](../src/ds4/ds4_kernels.cuh#L607) |
| `DS4_DOWN_ZC` | [src/ds4/ds4_kernels.cu:3354](../src/ds4/ds4_kernels.cu#L3354), [src/ds4/ds4_kernels.cuh:428](../src/ds4/ds4_kernels.cuh#L428), [src/ds4/ds4_model.cu:6209](../src/ds4/ds4_model.cu#L6209), [src/ds4/ds4_model.cu:6235](../src/ds4/ds4_model.cu#L6235), [src/ds4/ds4_model.cu:6275](../src/ds4/ds4_model.cu#L6275), [src/ds4/ds4_model.cu:9329](../src/ds4/ds4_model.cu#L9329) and 2 more |
| `DS4_DRAFT_DEV` | [src/ds4/ds4_model.cu:7437](../src/ds4/ds4_model.cu#L7437), [src/ds4/ds4_model.cu:7439](../src/ds4/ds4_model.cu#L7439) |
| `DS4_DRAFT_GPU` | [src/ds4/ds4_model.cu:7438](../src/ds4/ds4_model.cu#L7438), [src/ds4/ds4_model.cu:7439](../src/ds4/ds4_model.cu#L7439) |
| `DS4_DRAFT_TP` | [src/ds4/ds4_model.cu:1812](../src/ds4/ds4_model.cu#L1812) |
| `DS4_DRAFT_TP_MULTI` | [src/ds4/ds4_model.cu:1814](../src/ds4/ds4_model.cu#L1814) |
| `DS4_EG_LATE` | [src/ds4/ds4_model.cu:1196](../src/ds4/ds4_model.cu#L1196), [src/ds4/ds4_model.cu:1205](../src/ds4/ds4_model.cu#L1205), [src/ds4/ds4_model.cu:22939](../src/ds4/ds4_model.cu#L22939) |
| `DS4_EG_Y` | [src/ds4/ds4_model.cu:23581](../src/ds4/ds4_model.cu#L23581) |
| `DS4_FIN_FOLD` | [src/ds4/ds4_kernels.cu:2162](../src/ds4/ds4_kernels.cu#L2162), [src/ds4/ds4_kernels.cu:2307](../src/ds4/ds4_kernels.cu#L2307), [src/ds4/ds4_kernels.cu:3012](../src/ds4/ds4_kernels.cu#L3012), [src/ds4/ds4_kernels.cu:5624](../src/ds4/ds4_kernels.cu#L5624), [src/ds4/ds4_kernels.cuh:290](../src/ds4/ds4_kernels.cuh#L290), [src/ds4/ds4_kernels.cuh:314](../src/ds4/ds4_kernels.cuh#L314) and 8 more |
| `DS4_GROUP_CONSTANT` | [src/ds4/ds4_group.cuh:10](../src/ds4/ds4_group.cuh#L10), [src/ds4/ds4_group.cuh:12](../src/ds4/ds4_group.cuh#L12), [src/ds4/ds4_group.cuh:17](../src/ds4/ds4_group.cuh#L17), [src/ds4/ds4_group.cuh:58](../src/ds4/ds4_group.cuh#L58) |
| `DS4_HAVE_NVTX` | [src/ds4/ds4_model.cu:16](../src/ds4/ds4_model.cu#L16), [src/ds4/ds4_model.cu:18](../src/ds4/ds4_model.cu#L18), [src/ds4/ds4_model.cu:104](../src/ds4/ds4_model.cu#L104) |
| `DS4_HC_FUSE` | [src/ds4/ds4_model.cu:1514](../src/ds4/ds4_model.cu#L1514), [src/ds4/ds4_model.cu:3872](../src/ds4/ds4_model.cu#L3872), [src/ds4/ds4_model.cu:3873](../src/ds4/ds4_model.cu#L3873) |
| `DS4_HC_MSN` | [src/ds4/ds4_kernels.cu:634](../src/ds4/ds4_kernels.cu#L634), [src/ds4/ds4_kernels.cuh:125](../src/ds4/ds4_kernels.cuh#L125), [src/ds4/ds4_model.cu:1514](../src/ds4/ds4_model.cu#L1514), [src/ds4/ds4_model.cu:3866](../src/ds4/ds4_model.cu#L3866), [src/ds4/ds4_model.cu:3868](../src/ds4/ds4_model.cu#L3868), [src/ds4/ds4_model.cu:3873](../src/ds4/ds4_model.cu#L3873) and 7 more |
| `DS4_HELPER` | [src/ds4/ds4_model.cu:22070](../src/ds4/ds4_model.cu#L22070) |
| `DS4_INDEX_ALL_FAST` | [src/ds4/ds4_model.cu:22466](../src/ds4/ds4_model.cu#L22466), [src/ds4/ds4_model.cu:22698](../src/ds4/ds4_model.cu#L22698) |
| `DS4_INDEX_CAND_ALL_FAST` | [src/ds4/ds4_model.cu:22476](../src/ds4/ds4_model.cu#L22476) |
| `DS4_INDEX_DIRECT_GATHER` | [src/ds4/ds4_model.cu:22695](../src/ds4/ds4_model.cu#L22695) |
| `DS4_INDEX_QUERY_SKIP` | [src/ds4/ds4_model.cu:22470](../src/ds4/ds4_model.cu#L22470) |
| `DS4_INDEX_TC` | [src/ds4/ds4_kernels.cu:5078](../src/ds4/ds4_kernels.cu#L5078) |
| `DS4_KV_ONE` | [src/ds4/ds4_kernels.cu:3002](../src/ds4/ds4_kernels.cu#L3002), [src/ds4/ds4_kernels.cuh:312](../src/ds4/ds4_kernels.cuh#L312), [src/ds4/ds4_model.cu:1518](../src/ds4/ds4_model.cu#L1518), [src/ds4/ds4_model.cu:3901](../src/ds4/ds4_model.cu#L3901), [src/ds4/ds4_model.cu:3903](../src/ds4/ds4_model.cu#L3903), [src/ds4/ds4_model.cu:3907](../src/ds4/ds4_model.cu#L3907) and 1 more |
| `DS4_LOOKUP_DEEP` | [src/ds4/ds4_main.cpp:356](../src/ds4/ds4_main.cpp#L356) |
| `DS4_LOOKUP_TRUST` | [src/ds4/ds4_main.cpp:453](../src/ds4/ds4_main.cpp#L453) |
| `DS4_MULTI_ATTN` | [src/ds4/ds4_model.cu:23026](../src/ds4/ds4_model.cu#L23026) |
| `DS4_PACKED_ATTN` | [src/ds4/ds4_kernels.cu:5583](../src/ds4/ds4_kernels.cu#L5583) |
| `DS4_PIPE_P2P` | [src/ds4/ds4_model.cu:1506](../src/ds4/ds4_model.cu#L1506), [src/ds4/ds4_model.cu:3973](../src/ds4/ds4_model.cu#L3973), [src/ds4/ds4_model.cu:3975](../src/ds4/ds4_model.cu#L3975), [src/ds4/ds4_model.cu:22234](../src/ds4/ds4_model.cu#L22234), [src/ds4/ds4_model.cu:22245](../src/ds4/ds4_model.cu#L22245), [src/ds4/ds4_model.cu:22288](../src/ds4/ds4_model.cu#L22288) |
| `DS4_PLACE_UNIFORM` | [src/ds4/ds4_model.cu:7852](../src/ds4/ds4_model.cu#L7852) |
| `DS4_PUB_FOLD` | [src/ds4/ds4_kernels.cu:3617](../src/ds4/ds4_kernels.cu#L3617), [src/ds4/ds4_kernels.cu:4709](../src/ds4/ds4_kernels.cu#L4709), [src/ds4/ds4_kernels.cu:4710](../src/ds4/ds4_kernels.cu#L4710), [src/ds4/ds4_kernels.cu:4716](../src/ds4/ds4_kernels.cu#L4716), [src/ds4/ds4_kernels.cuh:508](../src/ds4/ds4_kernels.cuh#L508), [src/ds4/ds4_model.cu:650](../src/ds4/ds4_model.cu#L650) and 2 more |
| `DS4_ROUTER_ROWS` | [src/ds4/ds4_kernels.cu:969](../src/ds4/ds4_kernels.cu#L969), [src/ds4/ds4_kernels.cu:971](../src/ds4/ds4_kernels.cu#L971), [src/ds4/ds4_kernels.cu:4888](../src/ds4/ds4_kernels.cu#L4888), [src/ds4/ds4_kernels.cu:4892](../src/ds4/ds4_kernels.cu#L4892), [src/ds4/ds4_kernels.cu:4913](../src/ds4/ds4_kernels.cu#L4913), [src/ds4/ds4_kernels.cu:4923](../src/ds4/ds4_kernels.cu#L4923) and 1 more |
| `DS4_ROUTE_FUSE` | [src/ds4/ds4_kernels.cu:969](../src/ds4/ds4_kernels.cu#L969) |
| `DS4_ROUTE_WARP` | [src/ds4/ds4_kernels.cu:3655](../src/ds4/ds4_kernels.cu#L3655), [src/ds4/ds4_kernels.cu:3746](../src/ds4/ds4_kernels.cu#L3746), [src/ds4/ds4_kernels.cu:4704](../src/ds4/ds4_kernels.cu#L4704), [src/ds4/ds4_kernels.cu:4705](../src/ds4/ds4_kernels.cu#L4705), [src/ds4/ds4_kernels.cuh:507](../src/ds4/ds4_kernels.cuh#L507) |
| `DS4_SEED_RUNS` | [src/ds4/ds4_model.cu:23491](../src/ds4/ds4_model.cu#L23491) |
| `DS4_SKIP_CTL` | [src/ds4/ds4_model.cu:6109](../src/ds4/ds4_model.cu#L6109), [src/ds4/ds4_model.cu:9337](../src/ds4/ds4_model.cu#L9337), [src/ds4/ds4_model.cu:19770](../src/ds4/ds4_model.cu#L19770), [src/ds4/ds4_model.cu:19773](../src/ds4/ds4_model.cu#L19773) |
| `DS4_SKIP_UNPICKED_ROWS` | [src/ds4/ds4_model.cu:19771](../src/ds4/ds4_model.cu#L19771) |
| `DS4_SPEC_RELAX` | [src/ds4/ds4_main.cpp:307](../src/ds4/ds4_main.cpp#L307), [src/ds4/ds4_main.cpp:311](../src/ds4/ds4_main.cpp#L311), [src/ds4/ds4_main.cpp:315](../src/ds4/ds4_main.cpp#L315) |
| `DS4_TEST_LAYERS` | [src/ds4/ds4_model.cu:599](../src/ds4/ds4_model.cu#L599), [src/ds4/ds4_model.cu:3740](../src/ds4/ds4_model.cu#L3740), [src/ds4/ds4_model.cu:3743](../src/ds4/ds4_model.cu#L3743) |
| `DS4_TOPK_CHECK` | [src/ds4/ds4_radix.cuh:125](../src/ds4/ds4_radix.cuh#L125) |
| `DS4_TRACE_DECODE` | [src/ds4/ds4_main.cpp:49](../src/ds4/ds4_main.cpp#L49) |
| `DS4_TRACE_STEPS` | [src/ds4/ds4_main.cpp:51](../src/ds4/ds4_main.cpp#L51) |
| `DS4_TRACE_WARMUP` | [src/ds4/ds4_main.cpp:50](../src/ds4/ds4_main.cpp#L50) |
| `DS4_UNDO_DRAFT` | [src/ds4/ds4_model.cu:7127](../src/ds4/ds4_model.cu#L7127) |
| `DS4_UNDO_FIRST` | [src/ds4/ds4_main.cpp:1280](../src/ds4/ds4_main.cpp#L1280), [src/ds4/ds4_main.cpp:1672](../src/ds4/ds4_main.cpp#L1672), [src/ds4/ds4_main.cpp:1675](../src/ds4/ds4_main.cpp#L1675), [src/ds4/ds4_main.cpp:1676](../src/ds4/ds4_main.cpp#L1676) |
| `DS4_UNDO_HOST` | [src/ds4/ds4_kernels.cu:5796](../src/ds4/ds4_kernels.cu#L5796), [src/ds4/ds4_model.cu:10186](../src/ds4/ds4_model.cu#L10186), [src/ds4/ds4_model.cu:10191](../src/ds4/ds4_model.cu#L10191) |
| `DS4_UNDO_LOG` | [CMakeLists.txt:268](../CMakeLists.txt#L268), [serve/server.py:3360](../serve/server.py#L3360), [serve/server.py:6596](../serve/server.py#L6596), [serve/web/monitor.js:212](../serve/web/monitor.js#L212), [serve/web/monitor.js:231](../serve/web/monitor.js#L231), [src/ds4/ds4_kernels.cu:1214](../src/ds4/ds4_kernels.cu#L1214) and 17 more |
| `DS4_UNDO_VERIFY` | [src/ds4/ds4_model.cu:10196](../src/ds4/ds4_model.cu#L10196), [src/ds4/ds4_model.cu:10201](../src/ds4/ds4_model.cu#L10201), [src/ds4/ds4_model.cu:10307](../src/ds4/ds4_model.cu#L10307), [tests/ds4_undo_log_test.cpp:130](../tests/ds4_undo_log_test.cpp#L130), [tests/ds4_undo_log_test.cpp:202](../tests/ds4_undo_log_test.cpp#L202) |
| `DS4_X_EARLY` | [src/ds4/ds4_kernels.cu:941](../src/ds4/ds4_kernels.cu#L941), [src/ds4/ds4_kernels.cu:4905](../src/ds4/ds4_kernels.cu#L4905), [src/ds4/ds4_kernels.cuh:172](../src/ds4/ds4_kernels.cuh#L172), [src/ds4/ds4_kernels.cuh:506](../src/ds4/ds4_kernels.cuh#L506), [src/ds4/ds4_model.cu:1517](../src/ds4/ds4_model.cu#L1517), [src/ds4/ds4_model.cu:3884](../src/ds4/ds4_model.cu#L3884) and 3 more |
| `MAYA_BG_EVERY` | [serve/server.py:882](../serve/server.py#L882), [serve/server.py:892](../serve/server.py#L892) |
| `MAYA_BG_TOOLS` | [serve/server.py:881](../serve/server.py#L881), [serve/server.py:884](../serve/server.py#L884) |
| `MAYA_DS4_AR5_ROWS` | [src/ds4/ds4_kernels.cu:6048](../src/ds4/ds4_kernels.cu#L6048) |
| `MAYA_DS4_AR_BLOCKS` | [src/ds4/ds4_kernels.cu:6034](../src/ds4/ds4_kernels.cu#L6034) |
| `MAYA_DS4_AR_ONE` | [src/ds4/ds4_kernels.cu:4093](../src/ds4/ds4_kernels.cu#L4093), [src/ds4/ds4_kernels.cu:6040](../src/ds4/ds4_kernels.cu#L6040), [src/ds4/ds4_kernels.cu:6042](../src/ds4/ds4_kernels.cu#L6042) |
| `MAYA_DS4_ATTN_LINEAR` | [src/ds4/ds4_kernels.cu:5594](../src/ds4/ds4_kernels.cu#L5594) |
| `MAYA_DS4_ATTN_REG` | [src/ds4/ds4_kernels.cu:5610](../src/ds4/ds4_kernels.cu#L5610) |
| `MAYA_DS4_COMBINE_THREADS` | [src/ds4/ds4_gguf.cu:1020](../src/ds4/ds4_gguf.cu#L1020) |
| `MAYA_DS4_DN_TP4` | [src/ds4/ds4_iq.cu:1774](../src/ds4/ds4_iq.cu#L1774) |
| `MAYA_DS4_DRAFT_DEV` | [src/ds4/ds4_model.cu:7437](../src/ds4/ds4_model.cu#L7437) |
| `MAYA_DS4_DRAFT_TP` | [src/ds4/ds4_model.cu:1808](../src/ds4/ds4_model.cu#L1808), [src/ds4/ds4_model.cu:7362](../src/ds4/ds4_model.cu#L7362), [src/ds4/ds4_model.cu:7439](../src/ds4/ds4_model.cu#L7439), [src/ds4/ds4_model.cu:7442](../src/ds4/ds4_model.cu#L7442), [src/ds4/ds4_model.cu:7835](../src/ds4/ds4_model.cu#L7835), [src/ds4/ds4_model.cu:7840](../src/ds4/ds4_model.cu#L7840) and 6 more |
| `MAYA_DS4_DRAFT_TP_MULTI` | [src/ds4/ds4_model.cu:1813](../src/ds4/ds4_model.cu#L1813), [src/ds4/ds4_model.cu:17982](../src/ds4/ds4_model.cu#L17982) |
| `MAYA_DS4_GROUP_FAST` | [src/ds4/ds4_model.cu:23257](../src/ds4/ds4_model.cu#L23257) |
| `MAYA_DS4_HC_MSN` | [src/ds4/ds4_model.cu:3866](../src/ds4/ds4_model.cu#L3866) |
| `MAYA_DS4_HOST_PAR` | [src/ds4/ds4_model.cu:17383](../src/ds4/ds4_model.cu#L17383), [src/ds4/ds4_model.cu:17388](../src/ds4/ds4_model.cu#L17388) |
| `MAYA_DS4_INDEX_FAST` | [src/ds4/ds4_kernels.cu:5041](../src/ds4/ds4_kernels.cu#L5041) |
| `MAYA_DS4_IQ2_PACKED` | [src/ds4/ds4_iq.cu:1696](../src/ds4/ds4_iq.cu#L1696), [src/ds4/ds4_iq.cu:1703](../src/ds4/ds4_iq.cu#L1703) |
| `MAYA_DS4_IQ_ONLY` | [src/ds4/ds4_iq.cu:1699](../src/ds4/ds4_iq.cu#L1699) |
| `MAYA_DS4_LOOKUP_TRUST` | [include/strata/spec/draft_policy.hpp:56](../include/strata/spec/draft_policy.hpp#L56), [src/ds4/ds4_main.cpp:342](../src/ds4/ds4_main.cpp#L342), [src/ds4/ds4_main.cpp:352](../src/ds4/ds4_main.cpp#L352), [src/ds4/ds4_main.cpp:583](../src/ds4/ds4_main.cpp#L583) |
| `MAYA_DS4_NVTX` | [src/ds4/ds4_model.cu:97](../src/ds4/ds4_model.cu#L97), [src/ds4/ds4_model.cu:101](../src/ds4/ds4_model.cu#L101) |
| `MAYA_DS4_PREFIX_MIN` | [tools/ds4/slot_keep_test.py:411](../tools/ds4/slot_keep_test.py#L411) |
| `MAYA_DS4_Q6_UNIFORM` | [src/ds4/ds4_iq.cu:1943](../src/ds4/ds4_iq.cu#L1943) |
| `MAYA_DS4_Q8_SUBWARP` | [src/ds4/ds4_gguf.cu:1906](../src/ds4/ds4_gguf.cu#L1906), [src/ds4/ds4_gguf.cu:1909](../src/ds4/ds4_gguf.cu#L1909) |
| `MAYA_DS4_Q8_UNIFORM` | [src/ds4/ds4_gguf.cu:1897](../src/ds4/ds4_gguf.cu#L1897) |
| `MAYA_DS4_Q8_VECTOR` | [src/ds4/ds4_gguf.cu:1902](../src/ds4/ds4_gguf.cu#L1902) |
| `MAYA_DS4_RESIDENT_ABS` | [src/ds4/ds4_kernels.cu:4652](../src/ds4/ds4_kernels.cu#L4652) |
| `MAYA_DS4_RESIDENT_ABS_BLOCK` | [src/ds4/ds4_kernels.cu:4653](../src/ds4/ds4_kernels.cu#L4653) |
| `MAYA_DS4_RESIDENT_BIAS` | [src/ds4/ds4_kernels.cu:4649](../src/ds4/ds4_kernels.cu#L4649) |
| `MAYA_DS4_RESIDENT_BIAS_TOP` | [src/ds4/ds4_kernels.cu:4651](../src/ds4/ds4_kernels.cu#L4651) |
| `MAYA_DS4_RESIDENT_SKIP_W` | [src/ds4/ds4_kernels.cu:4628](../src/ds4/ds4_kernels.cu#L4628), [src/ds4/ds4_kernels.cu:4647](../src/ds4/ds4_kernels.cu#L4647) |
| `MAYA_DS4_RESIDENT_TOPK` | [src/ds4/ds4_kernels.cu:4628](../src/ds4/ds4_kernels.cu#L4628), [src/ds4/ds4_kernels.cu:4648](../src/ds4/ds4_kernels.cu#L4648) |
| `MAYA_DS4_ROUTER_EXACT` | [CMakeLists.txt:263](../CMakeLists.txt#L263), [src/ds4/ds4_model.cu:3201](../src/ds4/ds4_model.cu#L3201) |
| `MAYA_DS4_ROUTE_RANK` | [src/ds4/ds4_kernels.cu:4676](../src/ds4/ds4_kernels.cu#L4676) |
| `MAYA_DS4_SEED_RUNS` | [src/ds4/ds4_model.cu:23482](../src/ds4/ds4_model.cu#L23482) |
| `MAYA_DS4_SLOT_KEEP` | [src/ds4/ds4_main.cpp:937](../src/ds4/ds4_main.cpp#L937) |
| `MAYA_DS4_SLOT_SYNC` | [src/ds4/ds4_main.cpp:937](../src/ds4/ds4_main.cpp#L937), [src/ds4/ds4_main.cpp:942](../src/ds4/ds4_main.cpp#L942), [src/ds4/ds4_main.cpp:2175](../src/ds4/ds4_main.cpp#L2175) |
| `MAYA_DS4_SPEC_RELAX` | [src/ds4/ds4_main.cpp:307](../src/ds4/ds4_main.cpp#L307) |
| `MAYA_DS4_THP` | [src/ds4/ds4_os.hpp:504](../src/ds4/ds4_os.hpp#L504), [src/ds4/ds4_os.hpp:507](../src/ds4/ds4_os.hpp#L507) |
| `MAYA_DS4_TOPK_RADIX` | [src/ds4/ds4_kernels.cu:5163](../src/ds4/ds4_kernels.cu#L5163) |
| `MAYA_DS4_TP4_POST` | [src/ds4/ds4_kernels.cu:6056](../src/ds4/ds4_kernels.cu#L6056) |
| `MAYA_DS4_UNDO_VEC` | [src/ds4/ds4_kernels.cu:5799](../src/ds4/ds4_kernels.cu#L5799), [src/ds4/ds4_kernels.cu:5831](../src/ds4/ds4_kernels.cu#L5831) |
| `MAYA_DS4_WORKER_SPIN_US` | [src/ds4/ds4_model.cu:1060](../src/ds4/ds4_model.cu#L1060), [src/ds4/ds4_model.cu:1065](../src/ds4/ds4_model.cu#L1065) |
| `MAYA_IQ_DN_PAIR` | [src/ds4/ds4_iq.cu:1736](../src/ds4/ds4_iq.cu#L1736), [src/ds4/ds4_iq.cu:1738](../src/ds4/ds4_iq.cu#L1738), [src/ds4/ds4_iq.cu:1760](../src/ds4/ds4_iq.cu#L1760), [src/ds4/ds4_iq_dn_pair.hpp:7](../src/ds4/ds4_iq_dn_pair.hpp#L7), [tests/ds4_iq_dn_pair_test.cpp:1](../tests/ds4_iq_dn_pair_test.cpp#L1) |
| `MAYA_IQ_NE_EXACT` | [src/ds4/ds4_iq.cu:1794](../src/ds4/ds4_iq.cu#L1794), [src/ds4/ds4_iq.cu:1796](../src/ds4/ds4_iq.cu#L1796) |
| `MAYA_IQ_Q6_ROWS` | [src/ds4/ds4_iq.cu:1935](../src/ds4/ds4_iq.cu#L1935), [src/ds4/ds4_iq.cu:1964](../src/ds4/ds4_iq.cu#L1964) |
| `MAYA_LOOP_TOOL_BLOCK_ANY` | [serve/loop_guard.py:309](../serve/loop_guard.py#L309) |
| `MAYA_LOOP_TOOL_REPS_ANY` | [serve/loop_guard.py:308](../serve/loop_guard.py#L308) |
| `STRATA_DS4_AR_BLOCKS` | [src/ds4/ds4_kernels.cu:6029](../src/ds4/ds4_kernels.cu#L6029), [src/ds4/ds4_kernels.cu:6035](../src/ds4/ds4_kernels.cu#L6035) |
| `STRATA_DS4_CACHE_SCORE` | [src/ds4/ds4_model.cu:1899](../src/ds4/ds4_model.cu#L1899), [src/ds4/ds4_model.cu:1905](../src/ds4/ds4_model.cu#L1905) |
| `STRATA_DS4_COMBINE_THREADS` | [src/ds4/ds4_gguf.cu:1013](../src/ds4/ds4_gguf.cu#L1013), [src/ds4/ds4_gguf.cu:1021](../src/ds4/ds4_gguf.cu#L1021) |
| `STRATA_DS4_NO_LANE_WAIT` | [src/ds4/ds4_model.cu:23227](../src/ds4/ds4_model.cu#L23227), [src/ds4/ds4_model.cu:23231](../src/ds4/ds4_model.cu#L23231) |
| `STRATA_DS4_PROF` | [src/ds4/ds4_model.cu:18601](../src/ds4/ds4_model.cu#L18601), [src/ds4/ds4_model.cu:18606](../src/ds4/ds4_model.cu#L18606) |
| `STRATA_DS4_RESIDENT_ABS` | [src/ds4/ds4_kernels.cu:4640](../src/ds4/ds4_kernels.cu#L4640), [src/ds4/ds4_kernels.cu:4652](../src/ds4/ds4_kernels.cu#L4652) |
| `STRATA_DS4_RESIDENT_ABS_BLOCK` | [src/ds4/ds4_kernels.cu:4641](../src/ds4/ds4_kernels.cu#L4641), [src/ds4/ds4_kernels.cu:4653](../src/ds4/ds4_kernels.cu#L4653) |
| `STRATA_DS4_RESIDENT_BIAS` | [src/ds4/ds4_kernels.cu:4629](../src/ds4/ds4_kernels.cu#L4629), [src/ds4/ds4_kernels.cu:4649](../src/ds4/ds4_kernels.cu#L4649), [src/ds4/ds4_kernels.cuh:504](../src/ds4/ds4_kernels.cuh#L504) |
| `STRATA_DS4_RESIDENT_BIAS_TOP` | [src/ds4/ds4_kernels.cu:4651](../src/ds4/ds4_kernels.cu#L4651), [src/ds4/ds4_kernels.cuh:505](../src/ds4/ds4_kernels.cuh#L505) |
| `STRATA_DS4_RESIDENT_SKIP_W` | [src/ds4/ds4_kernels.cu:4647](../src/ds4/ds4_kernels.cu#L4647) |
| `STRATA_DS4_RESIDENT_TOPK` | [src/ds4/ds4_kernels.cu:4648](../src/ds4/ds4_kernels.cu#L4648) |

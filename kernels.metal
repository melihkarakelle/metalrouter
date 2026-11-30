// GPU maze router kernels (Metal). Grid layout: index = layer*HW + y*W + x.
#include <metal_stdlib>
using namespace metal;

#define INF 1e30f
#define SQ2 1.41421356f
// a relaxation counts only if it improves by more than float noise
inline bool better(float n, float c) { return n < c - 1e-3f - c * 1e-6f; }

struct Job {
    int x0, y0, w, h;
    int net, cls, src, dst;
    uint off;      // offset of this job's region in dist/cost buffers (in cells of one layer)
    uint poff;     // offset in path buffer
    int maxlen;
    int plen;      // output: path length (0 = failed)
};

struct Params {
    int W, H, NW, ncls;
    float pres;     // present-congestion factor
    float viacost;
    float dirpen;   // penalty for non-preferred direction (layer0 horizontal, layer1 vertical)
    int nitems;
    float bpen;     // cost factor of the second (bottom) layer
};

inline uint other_count(device const uint* m, int NW, int net) {
    uint c = 0;
    for (int k = 0; k < NW; k++) {
        uint w = m[k];
        if ((net >> 5) == k) w &= ~(1u << (net & 31));
        c += popcount(w);
    }
    return c;
}

// cost[3][h][w] per job (c0, c1, cvia) and dist init. One SIMD-group per job row.
kernel void prep(device const Job* jobs [[buffer(0)]],
                 device const int2* rowmap [[buffer(1)]],
                 constant Params& P [[buffer(2)]],
                 device const short* padT [[buffer(3)]],   // [cls][2][HW]
                 device const short* padV [[buffer(4)]],   // [cls][HW]
                 device const short* padIn [[buffer(5)]],  // [2][HW]
                 device const uint* maskT [[buffer(6)]],   // [cls][2][HW][NW]
                 device const uint* maskV [[buffer(7)]],   // [cls][HW][NW]
                 device const float* hist [[buffer(8)]],   // [2][HW]
                 device const float* histV [[buffer(9)]],  // [HW]
                 device float* cost [[buffer(10)]],
                 device float* dist [[buffer(11)]],
                 constant uint& nrows [[buffer(12)]],
                 uint gid [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint nsg [[simdgroups_per_threadgroup]])
{
    uint t = gid * nsg + sg;
    if (t >= nrows) return;
    int2 jr = rowmap[t];
    Job J = jobs[jr.x];
    int y = jr.y, w = J.w, h = J.h;
    uint HW = P.W * P.H;
    uint A = (uint)(w * h);
    int gy = J.y0 + y;
    int lab1 = J.net + 1;
    for (int x = lane; x < w; x += 32) {
        int gx = J.x0 + x;
        uint gi = gy * P.W + gx;
        uint li = J.off * 3 + y * w + x;
        for (int l = 0; l < 2; l++) {
            short lab = padT[(J.cls * 2 + l) * HW + gi];
            float c = INF;
            if (!(lab < 0 || (lab > 0 && lab != lab1))) {
                uint o = other_count(maskT + ((J.cls * 2 + l) * HW + gi) * P.NW, P.NW, J.net);
                c = (1.0f + hist[l * HW + gi]) * (1.0f + P.pres * (float)o) * (l ? P.bpen : 1.0f);
            }
            cost[li + l * A] = c;
            bool src = padIn[l * HW + gi] == J.src + 1;
            dist[J.off * 2 + l * A + y * w + x] = (src && c < INF) ? 0.0f : INF;
        }
        short lv = padV[J.cls * HW + gi];
        float cv = INF;
        if (!(lv < 0 || (lv > 0 && lv != lab1))) {
            uint o = other_count(maskV + (J.cls * HW + gi) * P.NW, P.NW, J.net);
            cv = P.viacost * (1.0f + histV[gi]) * (1.0f + P.pres * (float)o);
        }
        cost[li + 2 * A] = cv;
    }
}

// Horizontal relaxation of a whole row by one SIMD-group: the recurrence
// d[k] = min(v[k], d[k-1] + step[k]) is a (min,+) scan, solved per 32-cell chunk with
// prefix sums and a segmented prefix-min (segments start at blocked cells).
inline float row_scan(float v, float step, bool blocked, int k, thread float& carry, bool valid)
{
    float s = blocked ? 0.0f : step;
    float S = simd_prefix_inclusive_sum(s);
    float a = blocked ? INF : v - S;
    uint bm = (uint)static_cast<simd_vote::vote_t>(simd_ballot(blocked));
    uint below = bm & (k == 31 ? 0xffffffffu : ((1u << (k + 1)) - 1u));
    int st = below ? 31 - (int)clz(below) : -1;
    float m = a;
    for (ushort off = 1; off < 32; off <<= 1) {
        float o = simd_shuffle_up(m, off);
        if (k >= (int)off && k - (int)off >= st) m = min(m, o);
    }
    float d = (m >= INF) ? INF : S + m;
    if (st < 0 && carry < INF) d = min(d, carry + S);
    if (blocked) d = v;   // unchanged (INF unless it is a source)
    if (!valid) d = INF;
    return d;
}

kernel void sweep_h(device const Job* jobs [[buffer(0)]],
                    device const int2* rowmap [[buffer(1)]],
                    constant Params& P [[buffer(2)]],
                    device const float* cost [[buffer(10)]],
                    device float* dist [[buffer(11)]],
                    constant uint& nrows [[buffer(12)]],
                    device atomic_uint* changed [[buffer(13)]],
                    uint gid [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]])
{
    uint t = gid * nsg + sg;
    if (t >= nrows) return;
    int2 jr = rowmap[t];
    Job J = jobs[jr.x];
    int y = jr.y, w = J.w, h = J.h;
    uint A = (uint)(w * h);
    device float* D = dist + J.off * 2;
    device const float* C = cost + J.off * 3;
    float pen[2] = {1.0f, 1.0f + P.dirpen};   // horizontal: layer1 non-preferred
    bool ch = false;
    int k = (int)lane;
    for (int dir = 0; dir < 2; dir++) {
        float carry[2] = {INF, INF};
        for (int base = 0; base < w; base += 32) {
            int pos = base + k;
            bool valid = pos < w;
            int x = dir == 0 ? pos : w - 1 - pos;
            int px = dir == 0 ? x - 1 : x + 1;
            uint i = valid ? (uint)(y * w + x) : 0;
            float nd[2], cur[2];
            for (int l = 0; l < 2; l++) {
                device float* Dl = D + l * A;
                float c = valid ? C[l * A + i] : INF;
                cur[l] = valid ? Dl[i] : INF;
                float v = cur[l];
                bool blocked = !(c < INF);
                if (!blocked && px >= 0 && px < w) {
                    if (y > 0) v = min(v, Dl[(y - 1) * w + px] + c * SQ2);
                    if (y < h - 1) v = min(v, Dl[(y + 1) * w + px] + c * SQ2);
                }
                nd[l] = row_scan(v, c * pen[l], blocked, k, carry[l], valid);
            }
            if (valid) {
                float cv = C[2 * A + i];
                if (cv < INF) {
                    if (nd[1] + cv < nd[0] && C[i] < INF) nd[0] = nd[1] + cv;
                    if (nd[0] + cv < nd[1] && C[A + i] < INF) nd[1] = nd[0] + cv;
                }
                for (int l = 0; l < 2; l++)
                    if (better(nd[l], cur[l])) { D[l * A + i] = nd[l]; ch = true; }
            }
            int last = min(31, w - 1 - base);
            carry[0] = simd_shuffle(nd[0], (ushort)last);
            carry[1] = simd_shuffle(nd[1], (ushort)last);
        }
    }
    if (simd_any(ch) && lane == 0) atomic_store_explicit(&changed[jr.x], 1u, memory_order_relaxed);
}

// Vertical relaxation: each SIMD-group owns 32 adjacent columns of one job (colmap is padded
// so that groups never straddle jobs; padding lanes have x = -1). The previous row lives in
// registers; diagonal neighbours come from the adjacent lanes.
kernel void sweep_v(device const Job* jobs [[buffer(0)]],
                    device const int2* colmap [[buffer(1)]],
                    constant Params& P [[buffer(2)]],
                    device const float* cost [[buffer(10)]],
                    device float* dist [[buffer(11)]],
                    constant uint& ncols [[buffer(12)]],
                    device atomic_uint* changed [[buffer(13)]],
                    uint t [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]])
{
    int2 jc = t < ncols ? colmap[t] : int2(-1, -1);
    int job = simd_broadcast(jc.x, 0);
    if (job < 0) return;                       // whole group is padding
    Job J = jobs[job];
    int x = jc.y, w = J.w, h = J.h;
    bool valid = x >= 0;
    uint A = (uint)(w * h);
    device float* D = dist + J.off * 2;
    device const float* C = cost + J.off * 3;
    float pen[2] = {1.0f + P.dirpen, 1.0f};    // vertical: layer0 non-preferred
    bool ch = false;
    for (int dir = 0; dir < 2; dir++) {
        int ys = dir == 0 ? 1 : h - 2, ye = dir == 0 ? h : -1, dy = dir == 0 ? 1 : -1;
        float prev[2];
        for (int l = 0; l < 2; l++) prev[l] = valid ? D[l * A + (ys - dy) * w + x] : INF;
        for (int y = ys; y != ye; y += dy) {
            int py = y - dy;
            uint i = valid ? (uint)(y * w + x) : 0;
            float d[2], cur[2];
            for (int l = 0; l < 2; l++) {
                float left = simd_shuffle_up(prev[l], 1);
                float right = simd_shuffle_down(prev[l], 1);
                if (lane == 0) left = (valid && x > 0) ? D[l * A + py * w + x - 1] : INF;
                if (lane == 31) right = (valid && x < w - 1) ? D[l * A + py * w + x + 1] : INF;
                float c = valid ? C[l * A + i] : INF;
                cur[l] = valid ? D[l * A + i] : INF;
                float v = cur[l];
                if (c < INF) {
                    float b = prev[l] + c * pen[l];
                    b = min(b, min(left, right) + c * SQ2);
                    if (better(b, v)) v = b;
                }
                d[l] = v;
            }
            if (valid) {
                float cv = C[2 * A + i];
                if (cv < INF) {
                    if (better(d[1] + cv, d[0]) && C[i] < INF) d[0] = d[1] + cv;
                    if (better(d[0] + cv, d[1]) && C[A + i] < INF) d[1] = d[0] + cv;
                }
                for (int l = 0; l < 2; l++)
                    if (d[l] < cur[l]) { D[l * A + i] = d[l]; ch = true; }
            }
            prev[0] = d[0];
            prev[1] = d[1];
        }
    }
    if (simd_any(ch) && lane == 0) atomic_store_explicit(&changed[job], 1u, memory_order_relaxed);
}

// One thread per job: pick the cheapest target cell and walk back to the source.
// path entries: (l << 31) | (gy << 16) | gx
kernel void backtrace(device Job* jobs [[buffer(0)]],
                      constant Params& P [[buffer(2)]],
                      device const short* padIn [[buffer(5)]],
                      device const float* cost [[buffer(10)]],
                      device const float* dist [[buffer(11)]],
                      device uint* path [[buffer(14)]],
                      device const uint* active [[buffer(15)]],
                      device const uint* tcells [[buffer(21)]],
                      device const uint* toff [[buffer(22)]],
                      uint t [[thread_position_in_grid]], constant uint& nact [[buffer(12)]])
{
    if (t >= nact) return;
    uint j = active[t];
    Job J = jobs[j];
    int w = J.w, h = J.h;
    uint A = (uint)(w * h);
    uint HW = P.W * P.H;
    device const float* D = dist + J.off * 2;
    device const float* C = cost + J.off * 3;
    float best = INF; int bl = 0, bx = 0, by = 0;
    uint t0 = toff[j], t1 = toff[j + 1];   // per-job target cells (pads and/or own-net tree)
    for (uint q = t0; q < t1; q++) {
        uint e = tcells[q];
        int l = e >> 31, gx = e & 0xffff, gy = (e >> 16) & 0x7fff;
        int x = gx - J.x0, y = gy - J.y0;
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        float v = D[l * A + y * w + x];
        if (v < best) { best = v; bl = l; bx = x; by = y; }
    }
    if (best >= INF) { jobs[j].plen = 0; return; }
    int l = bl, x = bx, y = by, n = 0, pdx = 0, pdy = 0;
    device uint* out = path + J.poff;
    while (n < J.maxlen) {
        out[n++] = ((uint)l << 31) | ((uint)(J.y0 + y) << 16) | (uint)(J.x0 + x);
        float cur = D[l * A + y * w + x];
        if (cur <= 0.0f) break;
        float c = C[l * A + y * w + x];
        float hp = l == 0 ? 1.0f : 1.0f + P.dirpen;
        float vp = l == 0 ? 1.0f + P.dirpen : 1.0f;
        float bv = INF; int nl = l, nx = x, ny = y;
        float tol = 1e-3f + cur * 1e-5f;
        // keep going straight on (near-)ties: avoids staircases among equal-cost octile paths
        if (pdx != 0 || pdy != 0) {
            int qx = x + pdx, qy = y + pdy;
            if (qx >= 0 && qy >= 0 && qx < w && qy < h) {
                float step = (pdx != 0 && pdy != 0) ? SQ2 : (pdx != 0 ? hp : vp);
                float v = D[l * A + qy * w + qx] + c * step;
                if (v <= cur + tol && D[l * A + qy * w + qx] < cur) { bv = v - tol; nx = qx; ny = qy; }
            }
        }
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                int qx = x + dx, qy = y + dy;
                if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
                float step = (dx != 0 && dy != 0) ? SQ2 : (dx != 0 ? hp : vp);
                float v = D[l * A + qy * w + qx] + c * step;
                if (v < bv) { bv = v; nx = qx; ny = qy; nl = l; }
            }
        float cv = C[2 * A + y * w + x];
        if (cv < INF) {
            float v = D[(1 - l) * A + y * w + x] + cv;
            if (v < bv) { bv = v; nx = x; ny = y; nl = 1 - l; }
        }
        if (!(D[nl * A + ny * w + nx] < cur)) { n = 0; break; }   // no progress: failed
        if (nl == l) { pdx = nx - x; pdy = ny - y; } else { pdx = 0; pdy = 0; }
        l = nl; x = nx; y = ny;
    }
    if (n >= J.maxlen) n = 0;
    jobs[j].plen = n;
}

// Clear the bits of nets being rerouted. One thread per (grid cell word).
kernel void clear_bits(device uint* m [[buffer(6)]], device const uint* keep [[buffer(16)]],
                       constant Params& P [[buffer(2)]], uint t [[thread_position_in_grid]],
                       constant uint& n [[buffer(12)]])
{
    if (t >= n) return;
    m[t] &= keep[t % P.NW];
}

// Items: x | y<<16, meta = net | ocls<<16 | layer<<24 | isvia<<25.
// thr: [4][ncls][ncls] squared radii in cells: TT, TV (trace cand vs via), VT (via cand vs trace), VV
kernel void stamp(device const uint* items [[buffer(17)]],
                  device const uint* meta [[buffer(18)]],
                  constant Params& P [[buffer(2)]],
                  device atomic_uint* maskT [[buffer(6)]],
                  device atomic_uint* maskV [[buffer(7)]],
                  device const float* thr [[buffer(19)]],
                  uint2 tid [[thread_position_in_grid]])
{
    uint t = tid.x;
    int c = (int)tid.y;           // candidate class
    if (t >= (uint)P.nitems || c >= P.ncls) return;
    uint it = items[t], mt = meta[t];
    int gx = it & 0xffff, gy = it >> 16;
    int net = mt & 0xffff, o = (mt >> 16) & 0xff, l = (mt >> 24) & 1, isvia = (mt >> 25) & 1;
    int nc = P.ncls;
    uint HW = P.W * P.H;
    float rT = isvia ? thr[(1 * nc + c) * nc + o] : thr[(0 * nc + c) * nc + o];
    float rV = isvia ? thr[(3 * nc + c) * nc + o] : thr[(2 * nc + c) * nc + o];
    float rr = max(rT, rV);
    int R = (int)ceil(sqrt(rr));
    uint bit = 1u << (net & 31);
    int wd = net >> 5;
    for (int dy = -R; dy <= R; dy++) {
        int y = gy + dy;
        if (y < 0 || y >= P.H) continue;
        for (int dx = -R; dx <= R; dx++) {
            int x = gx + dx;
            if (x < 0 || x >= P.W) continue;
            float d2 = (float)(dx * dx + dy * dy);
            uint gi = y * P.W + x;
            if (d2 < rT) {
                if (isvia) {
                    atomic_fetch_or_explicit(&maskT[((c * 2 + 0) * HW + gi) * P.NW + wd], bit, memory_order_relaxed);
                    atomic_fetch_or_explicit(&maskT[((c * 2 + 1) * HW + gi) * P.NW + wd], bit, memory_order_relaxed);
                } else {
                    atomic_fetch_or_explicit(&maskT[((c * 2 + l) * HW + gi) * P.NW + wd], bit, memory_order_relaxed);
                }
            }
            if (d2 < rV)
                atomic_fetch_or_explicit(&maskV[(c * HW + gi) * P.NW + wd], bit, memory_order_relaxed);
        }
    }
}

// conflict flag per item: other nets present where this item sits
kernel void conflicts(device const uint* items [[buffer(17)]],
                      device const uint* meta [[buffer(18)]],
                      constant Params& P [[buffer(2)]],
                      device const uint* maskT [[buffer(6)]],
                      device const uint* maskV [[buffer(7)]],
                      device uint* flag [[buffer(20)]],
                      uint t [[thread_position_in_grid]])
{
    if (t >= (uint)P.nitems) return;
    uint it = items[t], mt = meta[t];
    int gx = it & 0xffff, gy = it >> 16;
    int net = mt & 0xffff, c = (mt >> 16) & 0xff, l = (mt >> 24) & 1, isvia = (mt >> 25) & 1;
    uint HW = P.W * P.H, gi = gy * P.W + gx;
    uint o = isvia ? other_count(maskV + (c * HW + gi) * P.NW, P.NW, net)
                   : other_count(maskT + ((c * 2 + l) * HW + gi) * P.NW, P.NW, net);
    flag[t] = o;
}

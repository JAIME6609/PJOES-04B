// Vietoris--Rips persistence through H1 for the 18-state water allocation study.
// The filtration parameter is edge length divided by the cloud diameter.
// Coefficients are in the field of two elements. No external C++ library is needed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace {
constexpr int MAX_N = 18;
constexpr int MAX_EDGES = MAX_N * (MAX_N - 1) / 2;
constexpr int MAX_BIRTHS = 64;
constexpr double TINY = 1e-9;
using Bits = std::uint64_t;

struct Edge {
    double length;
    int u, v;
    bool operator<(const Edge &o) const {
        if (length != o.length) return length < o.length;
        if (u != o.u) return u < o.u;
        return v < o.v;
    }
};
struct Bar { double birth, death; };

int root(int *parent, int v) {
    while (parent[v] != v) {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    return v;
}

// The pairwise partial sums match the original contiguous NumPy sum for
// the coordinate widths in this study. Disable fused multiply-add at build.
double distance(const double *x, const double *y, int dims) {
    double result = 0.0;
    int i = 0;
    if (dims >= 8) {
        double lanes[8] = {};
        for (; i + 7 < dims; i += 8) {
            for (int k = 0; k < 8; ++k) {
                const double z = x[i+k] - y[i+k];
                lanes[k] += z*z;
            }
        }
        result = ((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))
               + ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
    }
    for (; i < dims; ++i) {
        const double z = x[i] - y[i];
        result += z*z;
    }
    return std::sqrt(result);
}

double landscape(const Bar *bars, int count, int grid) {
    if (!count) return 0.0;
    const double upper = std::max(1.e-6, 1.05 * bars[count-1].death);
    const double step = upper / (grid-1);
    double result = 0.0, previous = 0.0, previous_x = 0.0;
    for (int j = 1; j < grid; ++j) {
        const double x = (j == grid-1 ? upper : j*step);
        double first=0.0, second=0.0, third=0.0;
        for (int i = 0; i < count; ++i) {
            const double y = std::min(x - bars[i].birth, bars[i].death - x);
            if (y > first) { third=second; second=first; first=y; }
            else if (y > second) { third=second; second=y; }
            else if (y > third) third=y;
        }
        const double value = first + second + third;
        result += (value+previous)*(x-previous_x)/2.0;
        previous_x=x;
        previous=value;
    }
    return result;
}

int one_cloud(const double *points, int n, int width, int grid, double cutoff,
              double *out, double *endpoints, int *counts) {
    Edge edges[MAX_EDGES];
    double diameter=0.0;
    int next=0;
    for (int u=0; u<n; ++u) {
        for (int v=u+1; v<n; ++v) {
            const double d=distance(points+u*width, points+v*width, width);
            if (!std::isfinite(d)) return -2;
            diameter=std::max(diameter,d);
            edges[next++]={d,u,v};
        }
    }
    std::sort(edges, edges+next);
    int parent[MAX_N];
    for (int v=0; v<n; ++v) parent[v]=v;
    unsigned neighbours[MAX_N]={};
    Bits edge_class[MAX_N][MAX_N]={}, relation[MAX_BIRTHS]={};
    double birth[MAX_BIRTHS]={};
    int births=0, live=0, finite=0;
    double p0=0.0, p1=0.0;
    Bar bars[MAX_BIRTHS];

    // Add each triangle when its final edge enters. Interleaving simplices
    // at a common filtration value changes only ties/zero-length pairs.
    // Forest edges have class zero. Each nonforest edge with no earlier
    // common neighbour creates a fundamental cycle. Otherwise the first
    // triangle expresses it as the xor of its two older edges. Subsequent
    // triangles impose relations on these cycles. Eliminate the latest
    // pivot first, which pairs a death with its youngest surviving birth.
    for (int i=0; i<next; ++i) {
        const Edge &e = edges[i];
        const int u=e.u, v=e.v;
        const double time=diameter>0 ? e.length/diameter : 0.0;
        if (time>cutoff) break;
        unsigned common = neighbours[u] & neighbours[v];
        neighbours[u] |= 1u<<v;
        neighbours[v] |= 1u<<u;
        if (!common) {
            const int ru=root(parent,u), rv=root(parent,v);
            if (ru!=rv) {
                parent[rv]=ru;
                if (time>TINY) p0+=time;
            } else {
                // Forest plus birth edges are triangle-free. On 18 vertices
                // there are at most floor(18^2/4) - 17 = 64 births in total.
                if (births>=MAX_BIRTHS) return -3;
                birth[births]=time;
                edge_class[u][v]=edge_class[v][u]=(Bits(1)<<births);
                ++births;
                ++live;
            }
            continue;
        }
        const int w=__builtin_ctz(common);
        common &= common-1;
        const Bits edge=edge_class[u][w] ^ edge_class[v][w];
        edge_class[u][v]=edge_class[v][u]=edge;
        while (common && live) {
            const int k=__builtin_ctz(common);
            common &= common-1;
            Bits column = edge ^ edge_class[u][k] ^ edge_class[v][k];
            while (column) {
                const int pivot=63-__builtin_clzll(column);
                if (relation[pivot]) {
                    column ^= relation[pivot];
                } else {
                    relation[pivot]=column;
                    --live;
                    if (time>birth[pivot]+TINY) {
                        bars[finite++]={birth[pivot],time};
                        p1+=time-birth[pivot];
                    }
                    break;
                }
            }
        }
    }
    if (endpoints && counts) {
        counts[0]=finite;
        counts[1]=live;
        for (int j=0; j<finite; ++j) {
            endpoints[2*j]=bars[j].birth;
            endpoints[2*j+1]=bars[j].death;
        }
    }
    out[0]=100.0*p1/(p0+TINY);
    out[1]=landscape(bars,finite,grid);
    out[2]=p0;
    out[3]=p1;
    return 0;
}
} // namespace

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int water_persistence(const double *points, std::size_t number,
              int n, int width, int grid, double cutoff, double *out,
              double *endpoints, int *counts) {
    if (n<1 || n>MAX_N || width<1 || grid<2 || cutoff<0) return -1;
    for (std::size_t i=0; i<number; ++i) {
        int result=one_cloud(points+i*n*width,n,width,grid,cutoff,
                             out+4*i,endpoints,counts);
        if (result) return result;
    }
    return 0;
}

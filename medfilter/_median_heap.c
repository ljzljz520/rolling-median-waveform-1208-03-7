/*
 * Sliding-window median: two heaps with lazy deletion.
 *
 * A max-heap holds the lower half of the window, a min-heap the upper half.
 * Nodes that leave the window are marked through the side ring and stay in
 * their heap until they reach the top, where they are discarded (lazy).
 * Even windows use the midpoint of the two middle values, rounded toward
 * negative infinity (the exact midpoint when the sum is even).
 */
#include <stdint.h>
#include <stdlib.h>

#define HEAP_GROW 4

typedef struct {
    int32_t value;
    int64_t idx;
} Node;

typedef struct {
    Node *a;
    int64_t n;
    int64_t cap;
} Heap;

static int heap_grow(Heap *h) {
    int64_t ncap = h->cap ? h->cap * 2 : 16;
    Node *p = (Node *)realloc(h->a, (size_t)ncap * sizeof(Node));
    if (!p) return -1;
    h->a = p;
    h->cap = ncap;
    return 0;
}

static int less_node(const Node *x, const Node *y) {
    if (x->value != y->value) return x->value < y->value;
    return x->idx < y->idx;
}

static int greater_node(const Node *x, const Node *y) {
    if (x->value != y->value) return x->value > y->value;
    return x->idx < y->idx;
}

/* max heap: parent greater than children */
static void sift_up_max(Heap *h, int64_t i) {
    Node v = h->a[i];
    while (i > 0) {
        int64_t p = (i - 1) >> 1;
        if (greater_node(&v, &h->a[p])) {
            h->a[i] = h->a[p];
            i = p;
        } else break;
    }
    h->a[i] = v;
}

static void sift_down_max(Heap *h, int64_t i) {
    Node v = h->a[i];
    int64_t half = h->n >> 1;
    while (i < half) {
        int64_t c = 2 * i + 1;
        int64_t r = c + 1;
        if (r < h->n && greater_node(&h->a[r], &h->a[c])) c = r;
        if (greater_node(&h->a[c], &v)) {
            h->a[i] = h->a[c];
            i = c;
        } else break;
    }
    h->a[i] = v;
}

/* min heap: parent smaller than children */
static void sift_up_min(Heap *h, int64_t i) {
    Node v = h->a[i];
    while (i > 0) {
        int64_t p = (i - 1) >> 1;
        if (less_node(&v, &h->a[p])) {
            h->a[i] = h->a[p];
            i = p;
        } else break;
    }
    h->a[i] = v;
}

static void sift_down_min(Heap *h, int64_t i) {
    Node v = h->a[i];
    int64_t half = h->n >> 1;
    while (i < half) {
        int64_t c = 2 * i + 1;
        int64_t r = c + 1;
        if (r < h->n && less_node(&h->a[r], &h->a[c])) c = r;
        if (less_node(&h->a[c], &v)) {
            h->a[i] = h->a[c];
            i = c;
        } else break;
    }
    h->a[i] = v;
}

static int push_max(Heap *h, Node v) {
    if (h->n == h->cap && heap_grow(h)) return -1;
    h->a[h->n++] = v;
    sift_up_max(h, h->n - 1);
    return 0;
}

static int push_min(Heap *h, Node v) {
    if (h->n == h->cap && heap_grow(h)) return -1;
    h->a[h->n++] = v;
    sift_up_min(h, h->n - 1);
    return 0;
}

static Node pop_max(Heap *h) {
    Node top = h->a[0];
    h->n--;
    if (h->n > 0) {
        h->a[0] = h->a[h->n];
        sift_down_max(h, 0);
    }
    return top;
}

static Node pop_min(Heap *h) {
    Node top = h->a[0];
    h->n--;
    if (h->n > 0) {
        h->a[0] = h->a[h->n];
        sift_down_min(h, 0);
    }
    return top;
}

/*
 * out[i] receives the median of x[max(0, i-w+1) .. i].
 * out has n entries; medians of partial prefixes are included.
 */
int rolling_median(const int32_t *x, int64_t n, int64_t w, double *out) {
    if (n <= 0 || w <= 0) return -1;
    if (w > n) w = n;

    Heap lo = {0, 0, 0}, hi = {0, 0, 0};
    if (heap_grow(&lo) || heap_grow(&hi)) return -1;

    /* side[k % w]: 1 = currently in lo, 0 = currently in hi */
    uint8_t *side = (uint8_t *)malloc((size_t)w * sizeof(uint8_t));
    if (!side) { free(lo.a); free(hi.a); return -1; }

    int64_t lo_valid = 0, hi_valid = 0;

    for (int64_t i = 0; i < n; i++) {
        int64_t left = i - w;          /* index that just left the window */
        int64_t cur = (i < w) ? (i + 1) : w;
        int64_t lo_target = (cur + 1) / 2;
        Node v = {x[i], i};

        /* the element leaving the window leaves one of the valid counts;
         * its node stays in its heap until it reaches the top (lazy) */
        if (left >= 0) {
            if (side[left % w]) lo_valid--;
            else hi_valid--;
        }

        /* insert: <= current median into lo, otherwise into hi */
        if (lo_valid == 0 || v.value <= lo.a[0].value) {
            if (push_max(&lo, v)) goto fail;
            side[i % w] = 1;
            lo_valid++;
        } else {
            if (push_min(&hi, v)) goto fail;
            side[i % w] = 0;
            hi_valid++;
        }

        /* rebalance to lo_valid == ceil(window/2) */
        while (lo_valid > lo_target) {
            Node t = pop_max(&lo);
            if (push_min(&hi, t)) goto fail;
            side[t.idx % w] = 0;
            lo_valid--;
            hi_valid++;
        }
        while (lo_valid < lo_target) {
            Node t = pop_min(&hi);
            if (push_max(&lo, t)) goto fail;
            side[t.idx % w] = 1;
            hi_valid--;
            lo_valid++;
        }

        /* expose valid tops by dropping stale nodes after rebalancing */
        while (lo.n > 0 && lo.a[0].idx <= left) pop_max(&lo);
        while (hi.n > 0 && hi.a[0].idx <= left) pop_min(&hi);

        if (cur & 1) {
            out[i] = (double)lo.a[0].value;
        } else {
            int64_t s = (int64_t)lo.a[0].value + (int64_t)hi.a[0].value;
            out[i] = (double)(s / 2) + (double)(s % 2) * 0.5;
        }
    }

    free(lo.a);
    free(hi.a);
    free(side);
    return 0;

fail:
    free(lo.a);
    free(hi.a);
    free(side);
    return -1;
}

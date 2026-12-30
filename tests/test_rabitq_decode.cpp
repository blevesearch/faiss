/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/IndexRaBitQ.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/RaBitQuantizer.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

namespace {

std::vector<float> random_vectors(size_t n, size_t d, int64_t seed) {
    std::vector<float> x(n * d);
    faiss::float_randn(x.data(), x.size(), seed);
    return x;
}

// Top-k ids of each query against the database: largest inner product, or
// smallest L2 distance.
std::vector<int64_t> top_k_ip(
        const float* xq,
        size_t nq,
        const float* xb,
        size_t nb,
        size_t d,
        size_t k,
        faiss::MetricType metric = faiss::METRIC_INNER_PRODUCT) {
    std::vector<int64_t> out(nq * k);
    std::vector<int64_t> order(nb);
    std::vector<float> ip(nb);
    for (size_t q = 0; q < nq; q++) {
        for (size_t i = 0; i < nb; i++) {
            ip[i] = metric == faiss::METRIC_L2
                    ? -faiss::fvec_L2sqr(xq + q * d, xb + i * d, d)
                    : faiss::fvec_inner_product(xq + q * d, xb + i * d, d);
        }
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
                order.begin(),
                order.begin() + k,
                order.end(),
                [&](int64_t a, int64_t b) { return ip[a] > ip[b]; });
        std::copy(order.begin(), order.begin() + k, out.begin() + q * k);
    }
    return out;
}

double recall_at_k(
        const std::vector<int64_t>& gt,
        const std::vector<int64_t>& res,
        size_t nq,
        size_t k) {
    size_t hits = 0;
    for (size_t q = 0; q < nq; q++) {
        for (size_t i = 0; i < k; i++) {
            const int64_t* r = res.data() + q * k;
            if (std::find(r, r + k, gt[q * k + i]) != r + k) {
                hits++;
            }
        }
    }
    return double(hits) / double(nq * k);
}

// Recall@10 of an exact inner-product search over the sa_decode output of an
// IndexIVFRaBitQ, as a caller that decodes codes and scores them does.
double decoded_ip_recall(size_t d, faiss::MetricType metric, size_t nb_bits) {
    const size_t nb = 4000, nq = 100, nlist = 8, k = 10;
    std::vector<float> xb = random_vectors(nb, d, 1234);
    std::vector<float> xq = random_vectors(nq, d, 5678);

    faiss::IndexFlat quantizer(d, metric);
    faiss::IndexIVFRaBitQ index(&quantizer, d, nlist, metric, true, nb_bits);
    index.train(nb, xb.data());

    std::vector<uint8_t> codes(nb * index.sa_code_size());
    index.sa_encode(nb, xb.data(), codes.data());
    std::vector<float> decoded(nb * d);
    index.sa_decode(nb, codes.data(), decoded.data());

    std::vector<int64_t> gt = top_k_ip(xq.data(), nq, xb.data(), nb, d, k);
    std::vector<int64_t> res =
            top_k_ip(xq.data(), nq, decoded.data(), nb, d, k);
    return recall_at_k(gt, res, nq, k);
}

using faiss::rabitq_utils::ExtraBitsFactors;
using faiss::rabitq_utils::SignBitFactorsWithError;

// Ex factors of one multi-bit code.
ExtraBitsFactors read_ex_factors(
        const uint8_t* code,
        size_t d,
        size_t nb_bits) {
    ExtraBitsFactors f;
    const size_t offset = (d + 7) / 8 + sizeof(SignBitFactorsWithError) +
            (d * (nb_bits - 1) + 7) / 8;
    std::memcpy(&f, code + offset, sizeof(f));
    return f;
}

// Decode one multi-bit code by reading every bit on its own: the reference
// for the two-byte reads in decode_core.
std::vector<float> reference_decode(
        const uint8_t* code,
        size_t d,
        size_t nb_bits,
        faiss::MetricType metric,
        const float* centroid) {
    const size_t ex_bits = nb_bits - 1;
    const uint8_t* ex_code =
            code + (d + 7) / 8 + sizeof(SignBitFactorsWithError);
    const ExtraBitsFactors f = read_ex_factors(code, d, nb_bits);
    float scale = std::abs(f.f_rescale_ex) *
            (metric == faiss::METRIC_L2 ? 0.5f : 1.0f);
    if (f.f_add_ex == 0.0f && f.f_rescale_ex == 1.0f) {
        scale = 0.0f;
    }
    std::vector<float> x(d);
    for (size_t j = 0; j < d; j++) {
        uint32_t ex = 0;
        for (size_t b = 0; b < ex_bits; b++) {
            const size_t pos = j * ex_bits + b;
            ex |= uint32_t((ex_code[pos / 8] >> (pos % 8)) & 1) << b;
        }
        const uint32_t sign = (code[j / 8] >> (j % 8)) & 1;
        if ((sign | ex) == 0 && centroid && centroid[j] == 0.0f) {
            x[j] = 0.0f;
            continue;
        }
        const float xu = float((sign << ex_bits) | ex) -
                (float(1u << ex_bits) - 0.5f);
        x[j] = scale * xu + (centroid ? centroid[j] : 0.0f);
    }
    return x;
}

} // namespace

// Before the fix, decode ignored the ex-bits, so every nb_bits had the recall
// of 1-bit codes.
TEST(RaBitQDecode, MultiBitUsesExBits) {
    for (size_t d : {64, 67}) {
        for (auto metric :
             {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
            std::vector<double> recall(10, 0.0);
            for (size_t nb_bits = 1; nb_bits <= 9; nb_bits++) {
                recall[nb_bits] = decoded_ip_recall(d, metric, nb_bits);
            }
            for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
                EXPECT_GE(recall[nb_bits] + 0.02, recall[nb_bits - 1])
                        << "d=" << d << " metric=" << metric
                        << " nb_bits=" << nb_bits;
            }
            EXPECT_GT(recall[2], recall[1] + 0.1)
                    << "d=" << d << " metric=" << metric;
            EXPECT_GT(recall[4], recall[1] + 0.25)
                    << "d=" << d << " metric=" << metric;
            EXPECT_GT(recall[9], 0.95) << "d=" << d << " metric=" << metric;
        }
    }
}

// For L2, the estimator is ||q - c||^2 + ||r||^2 - 2 <q - c, r_hat> with the
// same r_hat the decode rebuilds. So ||q - decoded||^2 minus the estimate is
// ||r_hat||^2 - ||r||^2 for every query: it depends on the vector only.
TEST(RaBitQDecode, MatchesL2Estimator) {
    const size_t d = 67, nb = 50, nq = 20;
    std::vector<float> xb = random_vectors(nb, d, 11);
    std::vector<float> xq = random_vectors(nq, d, 12);
    std::vector<float> c = random_vectors(1, d, 13);
    for (float& v : c) {
        v *= 0.3f;
    }

    for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
        faiss::RaBitQuantizer rq(d, faiss::METRIC_L2, nb_bits);
        std::vector<uint8_t> codes(nb * rq.code_size);
        rq.compute_codes_core(xb.data(), codes.data(), nb, c.data());
        std::vector<float> decoded(nb * d);
        rq.decode_core(codes.data(), decoded.data(), nb, c.data());

        std::unique_ptr<faiss::FlatCodesDistanceComputer> dc(
                rq.get_distance_computer(0, c.data()));
        auto* rdc = dynamic_cast<faiss::RaBitQDistanceComputer*>(dc.get());
        ASSERT_NE(rdc, nullptr);

        for (size_t i = 0; i < nb; i++) {
            const uint8_t* code = codes.data() + i * rq.code_size;
            float lo = INFINITY, hi = -INFINITY, scale = 0;
            for (size_t q = 0; q < nq; q++) {
                rdc->set_query(xq.data() + q * d);
                float est = rdc->distance_to_code_full(code);
                float dec = faiss::fvec_L2sqr(
                        xq.data() + q * d, decoded.data() + i * d, d);
                lo = std::min(lo, dec - est);
                hi = std::max(hi, dec - est);
                scale = std::max(scale, dec);
            }
            EXPECT_LT(hi - lo, 1e-4f * scale)
                    << "nb_bits=" << nb_bits << " i=" << i;
        }
    }
}

// The ex factors differ between L2 and IP but the codes do not, so both
// metrics decode a vector to the same values.
TEST(RaBitQDecode, SameForL2AndIP) {
    const size_t d = 67, nb = 50;
    std::vector<float> xb = random_vectors(nb, d, 21);
    std::vector<float> c = random_vectors(1, d, 22);

    for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
        std::vector<float> dec[2];
        int m = 0;
        for (auto metric :
             {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
            faiss::RaBitQuantizer rq(d, metric, nb_bits);
            std::vector<uint8_t> codes(nb * rq.code_size);
            rq.compute_codes_core(xb.data(), codes.data(), nb, c.data());
            dec[m].resize(nb * d);
            rq.decode_core(codes.data(), dec[m].data(), nb, c.data());
            m++;
        }
        for (size_t j = 0; j < nb * d; j++) {
            EXPECT_NEAR(dec[0][j], dec[1][j], 1e-4f * (1 + std::abs(dec[0][j])))
                    << "nb_bits=" << nb_bits << " j=" << j;
        }
    }
}

// A vector equal to the centroid, or closer to it than the encoder's 1e-10
// threshold, decodes to the centroid.
TEST(RaBitQDecode, ZeroResidual) {
    for (size_t d : {32, 67}) {
        std::vector<float> c = random_vectors(1, d, 31);
        c[0] = 0.0f;
        std::vector<float> x_near = c;
        x_near[0] = 1e-12f;
        const std::vector<float> zeros(d, 0.0f);

        for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
            for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
                faiss::RaBitQuantizer rq(d, metric, nb_bits);
                std::vector<uint8_t> code(rq.code_size);
                std::vector<float> out(d);

                for (const auto* x : {&c, &x_near}) {
                    rq.compute_codes_core(x->data(), code.data(), 1, c.data());
                    rq.decode_core(code.data(), out.data(), 1, c.data());
                    for (size_t j = 0; j < d; j++) {
                        EXPECT_NEAR(out[j], c[j], 1e-6f)
                                << "d=" << d << " metric=" << metric
                                << " nb_bits=" << nb_bits
                                << " near=" << (x == &x_near) << " j=" << j;
                    }
                }

                // Without a centroid, the zero vector is the zero residual.
                rq.compute_codes_core(zeros.data(), code.data(), 1, nullptr);
                rq.decode_core(code.data(), out.data(), 1, nullptr);
                for (size_t j = 0; j < d; j++) {
                    EXPECT_EQ(out[j], 0.0f) << "d=" << d << " metric=" << metric
                                            << " nb_bits=" << nb_bits;
                }
            }
        }
    }
}

// The fast two-byte reads give the same values as reading each bit on its
// own, for every ex_bits, for d that is and is not a multiple of 8 (the last
// dimension reads the first byte of ExtraBitsFactors), with and without a
// centroid.
TEST(RaBitQDecode, MatchesBitByBitReference) {
    for (size_t d : {1, 3, 7, 8, 9, 15, 17, 33, 100}) {
        const size_t nb = 20;
        std::vector<float> xb = random_vectors(nb, d, 41 + d);
        std::vector<float> c = random_vectors(1, d, 42 + d);
        for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
            for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
                for (const float* centroid : {(const float*)c.data(),
                                              (const float*)nullptr}) {
                    faiss::RaBitQuantizer rq(d, metric, nb_bits);
                    std::vector<uint8_t> codes(nb * rq.code_size);
                    rq.compute_codes_core(
                            xb.data(), codes.data(), nb, centroid);
                    std::vector<float> out(nb * d);
                    rq.decode_core(codes.data(), out.data(), nb, centroid);
                    for (size_t i = 0; i < nb; i++) {
                        std::vector<float> ref = reference_decode(
                                codes.data() + i * rq.code_size,
                                d,
                                nb_bits,
                                metric,
                                centroid);
                        for (size_t j = 0; j < d; j++) {
                            EXPECT_NEAR(
                                    out[i * d + j],
                                    ref[j],
                                    1e-5f * (1 + std::abs(ref[j])))
                                    << "d=" << d << " metric=" << metric
                                    << " nb_bits=" << nb_bits
                                    << " centroid=" << (centroid != nullptr)
                                    << " i=" << i << " j=" << j;
                        }
                    }
                }
            }
        }
    }
}

// The zero-residual check relies on every other code having
// f_rescale_ex < 0. Check that, and that the decoded residual keeps the
// unbiased scale <decoded - c, r> = ||r||^2, for residual norms from the
// encoder's 1e-10 threshold up to 1e15, a single non-zero coordinate and
// equal coordinates. Residuals under the threshold must decode to c.
TEST(RaBitQDecode, RescaleSignAndExtremeResiduals) {
    const size_t d = 67;
    const std::vector<float> g = random_vectors(1, d, 52);
    const std::vector<float> cg = random_vectors(1, d, 51);
    struct Case {
        std::vector<float> c, r;
    };
    std::vector<Case> cases;
    // The centroid has the residual's scale so that c + r keeps r in float.
    for (float s : {1e-9f, 1e-6f, 1.0f, 1e6f, 1e15f}) {
        Case cs{std::vector<float>(d), std::vector<float>(d)};
        for (size_t j = 0; j < d; j++) {
            cs.c[j] = s * cg[j];
            cs.r[j] = s * g[j];
        }
        cases.push_back(cs);
    }
    Case one{cg, std::vector<float>(d, 0.0f)};
    one.r[5] = -3.0f;
    cases.push_back(one);
    cases.push_back(Case{cg, std::vector<float>(d, 0.25f)});
    for (float t : {2e-10f, 5e-11f}) {
        Case tiny{std::vector<float>(d, 0.0f), std::vector<float>(d, 0.0f)};
        tiny.r[0] = t;
        cases.push_back(tiny);
    }

    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
            faiss::RaBitQuantizer rq(d, metric, nb_bits);
            std::vector<uint8_t> code(rq.code_size);
            std::vector<float> x(d), out(d);
            for (size_t k = 0; k < cases.size(); k++) {
                const std::vector<float>& c = cases[k].c;
                double rr = 0;
                for (size_t j = 0; j < d; j++) {
                    x[j] = c[j] + cases[k].r[j];
                    const double rj = double(x[j] - c[j]);
                    rr += rj * rj;
                }
                rq.compute_codes_core(x.data(), code.data(), 1, c.data());
                rq.decode_core(code.data(), out.data(), 1, c.data());
                const ExtraBitsFactors f =
                        read_ex_factors(code.data(), d, nb_bits);
                if (std::sqrt(rr) < 1e-10) {
                    EXPECT_EQ(f.f_add_ex, 0.0f);
                    EXPECT_EQ(f.f_rescale_ex, 1.0f);
                    for (size_t j = 0; j < d; j++) {
                        EXPECT_EQ(out[j], c[j]) << "k=" << k << " j=" << j;
                    }
                    continue;
                }
                EXPECT_LT(f.f_rescale_ex, 0.0f)
                        << "metric=" << metric << " nb_bits=" << nb_bits
                        << " k=" << k;
                double ip = 0;
                for (size_t j = 0; j < d; j++) {
                    ASSERT_TRUE(std::isfinite(out[j]));
                    ip += (double(out[j]) - double(c[j])) * double(x[j] - c[j]);
                }
                EXPECT_NEAR(ip, rr, 1e-3 * rr)
                        << "metric=" << metric << " nb_bits=" << nb_bits
                        << " k=" << k;
            }
        }
    }
}

// A dimension where the centroid is exactly 0 and the vector is 0 decodes to
// exactly 0. Without a centroid the same bytes keep the most negative value,
// since a real value there would be zeroed too.
TEST(RaBitQDecode, ZeroCentroidDimension) {
    const size_t d = 37;
    std::vector<float> c = random_vectors(1, d, 91);
    std::vector<float> x = random_vectors(1, d, 92);
    for (size_t j = 0; j < d; j += 5) {
        c[j] = 0.0f;
        x[j] = 0.0f;
    }
    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
            const size_t ex_bits = nb_bits - 1;
            faiss::RaBitQuantizer rq(d, metric, nb_bits);
            std::vector<uint8_t> code(rq.code_size);
            std::vector<float> out(d);

            rq.compute_codes_core(x.data(), code.data(), 1, c.data());
            rq.decode_core(code.data(), out.data(), 1, c.data());
            for (size_t j = 0; j < d; j += 5) {
                EXPECT_EQ(out[j], 0.0f) << "metric=" << metric
                                        << " nb_bits=" << nb_bits << " j=" << j;
            }

            rq.compute_codes_core(x.data(), code.data(), 1, nullptr);
            rq.decode_core(code.data(), out.data(), 1, nullptr);
            const ExtraBitsFactors f = read_ex_factors(code.data(), d, nb_bits);
            const float scale = std::abs(f.f_rescale_ex) *
                    (metric == faiss::METRIC_L2 ? 0.5f : 1.0f);
            for (size_t j = 0; j < d; j += 5) {
                EXPECT_NEAR(
                        out[j],
                        -scale * (float(1u << ex_bits) - 0.5f),
                        1e-5f * (1 + std::abs(out[j])))
                        << "metric=" << metric << " nb_bits=" << nb_bits
                        << " j=" << j;
            }
        }
    }
}

// Zero-padded vectors keep multi-bit recall for both metrics. The queries
// are not 0 on the padding, so the decoded padding values count in the
// scores. Without the zero-centroid check, 8-bit L2 recall here is below the
// 1-bit decode's.
TEST(RaBitQDecode, ZeroPaddedRecall) {
    const size_t dd = 64, d = 80, nb = 4000, nq = 100, nlist = 8, k = 10;
    std::vector<float> xb = random_vectors(nb, d, 101);
    std::vector<float> xq = random_vectors(nq, d, 102);
    for (size_t i = 0; i < nb; i++) {
        std::fill(xb.begin() + i * d + dd, xb.begin() + (i + 1) * d, 0.0f);
    }
    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        const std::vector<int64_t> gt =
                top_k_ip(xq.data(), nq, xb.data(), nb, d, k, metric);
        for (size_t nb_bits : {4, 8, 9}) {
            faiss::IndexFlat quantizer(d, metric);
            faiss::IndexIVFRaBitQ index(
                    &quantizer, d, nlist, metric, true, nb_bits);
            index.train(nb, xb.data());
            std::vector<uint8_t> codes(nb * index.sa_code_size());
            index.sa_encode(nb, xb.data(), codes.data());
            std::vector<float> decoded(nb * d);
            index.sa_decode(nb, codes.data(), decoded.data());
            const double r = recall_at_k(
                    gt,
                    top_k_ip(xq.data(), nq, decoded.data(), nb, d, k, metric),
                    nq,
                    k);
            EXPECT_GT(r, nb_bits == 4 ? 0.75 : 0.95)
                    << "metric=" << metric << " nb_bits=" << nb_bits;
        }
    }
}

// The 8.5 encoder stores a residual coordinate of exactly 0 with sign bit 0
// and ex code 0, the bytes of the most negative value. Where the centroid is
// not 0 it decodes there. The bytes are part of the stored format: a change
// here is a format change.
TEST(RaBitQDecode, ExactZeroCoordinateBytesUnchanged) {
    const size_t d = 32;
    std::vector<float> c = random_vectors(1, d, 61);
    std::vector<float> x = random_vectors(1, d, 62);
    for (size_t j = 0; j < d; j += 4) {
        x[j] = c[j];
    }
    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        for (size_t nb_bits = 2; nb_bits <= 9; nb_bits++) {
            const size_t ex_bits = nb_bits - 1;
            faiss::RaBitQuantizer rq(d, metric, nb_bits);
            std::vector<uint8_t> code(rq.code_size);
            rq.compute_codes_core(x.data(), code.data(), 1, c.data());
            const uint8_t* ex_code =
                    code.data() + (d + 7) / 8 + sizeof(SignBitFactorsWithError);
            const ExtraBitsFactors f = read_ex_factors(code.data(), d, nb_bits);
            const float scale = std::abs(f.f_rescale_ex) *
                    (metric == faiss::METRIC_L2 ? 0.5f : 1.0f);
            std::vector<float> out(d);
            rq.decode_core(code.data(), out.data(), 1, c.data());
            for (size_t j = 0; j < d; j += 4) {
                EXPECT_EQ((code[j / 8] >> (j % 8)) & 1, 0);
                for (size_t b = 0; b < ex_bits; b++) {
                    const size_t pos = j * ex_bits + b;
                    EXPECT_EQ((ex_code[pos / 8] >> (pos % 8)) & 1, 0)
                            << "metric=" << metric << " nb_bits=" << nb_bits
                            << " j=" << j;
                }
                EXPECT_NEAR(
                        out[j],
                        c[j] - scale * (float(1u << ex_bits) - 0.5f),
                        1e-5f * (1 + std::abs(out[j])));
            }
        }
    }
}

// The flat index decodes a batch in one decode_core call (the OpenMP loop
// runs for n > 1000); each row must match decoding it alone.
TEST(RaBitQDecode, BatchMatchesRows) {
    const size_t d = 67, nb = 2000;
    std::vector<float> xb = random_vectors(nb, d, 71);
    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        for (uint8_t nb_bits : {2, 5, 9}) {
            faiss::IndexRaBitQ index(d, metric, nb_bits);
            index.train(nb, xb.data());
            std::vector<uint8_t> codes(nb * index.sa_code_size());
            index.sa_encode(nb, xb.data(), codes.data());
            std::vector<float> batch(nb * d), row(d);
            index.sa_decode(nb, codes.data(), batch.data());
            for (size_t i = 0; i < nb; i++) {
                index.sa_decode(
                        1, codes.data() + i * index.sa_code_size(), row.data());
                ASSERT_EQ(
                        0, std::memcmp(row.data(), batch.data() + i * d, d * 4))
                        << "metric=" << metric << " nb_bits=" << int(nb_bits)
                        << " i=" << i;
            }
        }
    }
}

// reconstruct() of stored vectors and sa_decode() of their codes are the same,
// before and after an index write and read.
TEST(RaBitQDecode, ReconstructAndSerialize) {
    const size_t d = 67, nb = 500, nlist = 4;
    std::vector<float> xb = random_vectors(nb, d, 81);
    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        for (uint8_t nb_bits : {2, 9}) {
            faiss::IndexFlat quantizer(d, metric);
            faiss::IndexIVFRaBitQ index(
                    &quantizer, d, nlist, metric, true, nb_bits);
            index.train(nb, xb.data());
            index.add(nb, xb.data());
            index.make_direct_map();

            std::vector<uint8_t> codes(nb * index.sa_code_size());
            index.sa_encode(nb, xb.data(), codes.data());
            std::vector<float> decoded(nb * d), recons(d);
            index.sa_decode(nb, codes.data(), decoded.data());
            for (size_t i = 0; i < nb; i++) {
                index.reconstruct(i, recons.data());
                for (size_t j = 0; j < d; j++) {
                    ASSERT_EQ(recons[j], decoded[i * d + j])
                            << "metric=" << metric
                            << " nb_bits=" << int(nb_bits) << " i=" << i;
                }
            }

            faiss::VectorIOWriter w;
            faiss::write_index(&index, &w);
            faiss::VectorIOReader r;
            r.data = w.data;
            std::unique_ptr<faiss::Index> loaded(faiss::read_index(&r));
            std::vector<float> decoded2(nb * d);
            loaded->sa_decode(nb, codes.data(), decoded2.data());
            ASSERT_EQ(
                    0, std::memcmp(decoded.data(), decoded2.data(), nb * d * 4))
                    << "metric=" << metric << " nb_bits=" << int(nb_bits);
        }
    }
}

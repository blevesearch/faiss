/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Copyright 2023-present Facebook. All Rights Reserved.
// -*- c++ -*-
#include "IndexIVF_c_ex.h"
#include <faiss/IndexIVF.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/IndexBinaryIVF.h>
#include <faiss/IndexFlatCodes.h>
#include <faiss/clone_index.h>
#include <cstring>
#include "macros_impl.h"

using faiss::IndexIVF;
using faiss::IndexIVFRaBitQ;
using faiss::SearchParameters;
using faiss::SearchParametersIVF;

int faiss_IndexIVF_set_direct_map(FaissIndexIVF* index, int direct_map_type) {
    try {
        reinterpret_cast<IndexIVF*>(index)->set_direct_map_type(
                static_cast<faiss::DirectMap::Type>(direct_map_type));
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVF_list_vector_count(
        const FaissIndexIVF* index,
        idx_t* list_counts,
        size_t list_counts_size,
        const FaissSearchParametersIVF* params) {
    try {
        reinterpret_cast<const IndexIVF*>(index)->ivf_list_vector_count(
                list_counts,
                list_counts_size,
                reinterpret_cast<const faiss::SearchParameters*>(params));
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVF_search_closest_eligible_centroids(
        const FaissIndexIVF* index,
        idx_t n,
        const float* query,
        idx_t k,
        float* centroid_distances,
        idx_t* centroid_ids,
        const FaissSearchParameters* params) {
    try {
        reinterpret_cast<const IndexIVF*>(index)->quantizer->search(
                n,
                query,
                k,
                centroid_distances,
                centroid_ids,
                reinterpret_cast<const faiss::SearchParameters*>(params));
    }
    CATCH_AND_HANDLE
}

int faiss_Set_quantizers(FaissIndex* target, FaissIndex* source) {
    try {
        auto* tgt = reinterpret_cast<faiss::Index*>(target);
        auto* src = reinterpret_cast<faiss::Index*>(source);

        if (tgt == nullptr || src == nullptr) {
            return -1;
        }

        // -------- IndexIVFScalarQuantizer --------
        if (auto* tgt_ivfsq = dynamic_cast<faiss::IndexIVFScalarQuantizer*>(tgt)) {
            auto* src_ivfsq = dynamic_cast<faiss::IndexIVFScalarQuantizer*>(src);
            if (src_ivfsq == nullptr) {
                return -1;
            }

            tgt_ivfsq->quantizer = clone_index(src_ivfsq->quantizer);
            tgt_ivfsq->is_trained = true;
            tgt_ivfsq->sq = src_ivfsq->sq;
            return 0;
        }

        // --------- IndexSQ ---------
        if (auto* tgt_sq = dynamic_cast<faiss::IndexScalarQuantizer*>(tgt)) {
            auto* src_sq = dynamic_cast<faiss::IndexScalarQuantizer*>(src);
            if (src_sq == nullptr) {
                return -1;
            }

            tgt_sq->is_trained = true;
            tgt_sq->sq = src_sq->sq;
            return 0;
        }

        // -------- IndexIVFRaBitQ --------
        if (auto* tgt_rabitq = dynamic_cast<faiss::IndexIVFRaBitQ*>(tgt)) {
            auto* src_rabitq = dynamic_cast<faiss::IndexIVFRaBitQ*>(src);
            if (src_rabitq == nullptr) {
                return -1;
            }

            tgt_rabitq->quantizer = clone_index(src_rabitq->quantizer);
            tgt_rabitq->is_trained = true;
            tgt_rabitq->rabitq = src_rabitq->rabitq;
            return 0;
        }

        // Unsupported type
        return -1;
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVF_search_preassigned_with_params(
        const FaissIndexIVF* index,
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* assign,
        const float* centroid_dis,
        float* distances,
        idx_t* labels,
        int store_pairs,
        const FaissSearchParametersIVF* params) {
    try {
        reinterpret_cast<const IndexIVF*>(index)->search_preassigned(
                n,
                x,
                k,
                assign,
                centroid_dis,
                distances,
                labels,
                store_pairs,
                reinterpret_cast<const faiss::SearchParametersIVF*>(params));
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVF_compute_distance_to_codes_for_list(
        FaissIndexIVF* index,
        idx_t list_no,
        const float* x,
        idx_t n,
        const uint8_t* codes,
        float* dists,
        float* dist_table) {
    try {
        reinterpret_cast<IndexIVF*>(index)->compute_distance_to_codes_for_list(
                list_no, x, n, codes, dists, dist_table);
        return 0;
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVF_get_centroids_and_cardinality(
        const FaissIndexIVF* index,
        float* centroid_vectors,
        size_t* cardinalities,
        idx_t* centroid_ids) {
    try {
        reinterpret_cast<const IndexIVF*>(index)->get_centroids_and_cardinality(
            centroid_vectors, cardinalities, centroid_ids);
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVF_compute_distance_table(
        FaissIndexIVF* index,
        const float* x,
        float* dist_table) {
    try {
        reinterpret_cast<IndexIVF*>(index)->compute_distance_table(
                x, dist_table);
        return 0;
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVF_has_RaBitQ(FaissIndex* index) {
    try {
        faiss::Index* idx = reinterpret_cast<faiss::Index*>(index);

        faiss::IndexIVFRaBitQ* ivf_rq =
            dynamic_cast<faiss::IndexIVFRaBitQ*>(idx);

        if (ivf_rq) {
            return 0;
        }

        return -1;
    }
    CATCH_AND_HANDLE
}

int faiss_SearchParametersRaBitQ_new_with(
        FaissSearchParametersIVF** p_sp,
        FaissIDSelector* sel,
        size_t nprobe,
        size_t max_codes) {
    try {
        faiss::IVFRaBitQSearchParameters* rqsp = new faiss::IVFRaBitQSearchParameters;
        rqsp->centered = true;
        rqsp->qb = 4;
        rqsp->sel = reinterpret_cast<faiss::IDSelector*>(sel);
        rqsp->nprobe = nprobe;
        rqsp->max_codes = max_codes;

        *p_sp = reinterpret_cast<FaissSearchParametersIVF*>(rqsp);
        return 0;
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVFRaBitQ_compute_distance_with_precomputed(
        FaissIndexIVF* index,
        idx_t list_no,
        const float* x,
        idx_t n,
        const uint8_t* codes,
        float* dists,
        uint8_t* query_bp,
        size_t* query_bp_size) {
    try {
        auto* rabitq_index = dynamic_cast<IndexIVFRaBitQ*>(
                reinterpret_cast<IndexIVF*>(index));
        FAISS_THROW_IF_NOT_MSG(
                rabitq_index,
                "index is not an IndexIVFRaBitQ instance");
        rabitq_index->compute_distance_to_codes_with_precomputed(
                list_no, x, n, codes, dists,
                query_bp, query_bp_size);
        return 0;
    }
    CATCH_AND_HANDLE
}

int faiss_IndexIVFRaBitQ_query_bitplanes_size(
        FaissIndexIVF* index,
        size_t* size) {
    try {
        auto* rabitq_index = dynamic_cast<IndexIVFRaBitQ*>(
                reinterpret_cast<IndexIVF*>(index));
        FAISS_THROW_IF_NOT_MSG(
                rabitq_index,
                "index is not an IndexIVFRaBitQ instance");
        *size = rabitq_index->query_bitplanes_size();
        return 0;
    }
    CATCH_AND_HANDLE
}

namespace {

// Extract the raw centroid bytes of an IVF index's coarse quantizer, along
// with the code size. Returns false if the quantizer is not a flat-codes
// index, in which case no byte-wise comparison is possible and we
// conservatively report the layouts as different.
bool coarse_quantizer_codes(
        const IndexIVF* ivf,
        const uint8_t** codes,
        size_t* code_size) {
    if (ivf == nullptr || ivf->quantizer == nullptr) {
        return false;
    }
    const auto* flat =
            dynamic_cast<const faiss::IndexFlatCodes*>(ivf->quantizer);
    if (flat == nullptr) {
        return false;
    }
    *codes = flat->codes.data();
    *code_size = flat->code_size;
    return true;
}

} // namespace

int faiss_IndexIVF_same_coarse_quantizer(
        const FaissIndexIVF* a,
        const FaissIndexIVF* b,
        int* out) {
    try {
        FAISS_THROW_IF_NOT_MSG(out, "output pointer must not be null");
        *out = 0;

        const auto* ivf_a = reinterpret_cast<const IndexIVF*>(a);
        const auto* ivf_b = reinterpret_cast<const IndexIVF*>(b);
        if (ivf_a == nullptr || ivf_b == nullptr) {
            return 0;
        }
        // The same object trivially shares its own layout.
        if (ivf_a == ivf_b || ivf_a->quantizer == ivf_b->quantizer) {
            *out = 1;
            return 0;
        }
        if (ivf_a->d != ivf_b->d || ivf_a->nlist != ivf_b->nlist ||
            ivf_a->metric_type != ivf_b->metric_type) {
            return 0;
        }
        if (ivf_a->quantizer == nullptr || ivf_b->quantizer == nullptr) {
            return 0;
        }
        // A quantizer holding fewer centroids than nlist was never fully
        // trained; list numbers would not line up.
        if (ivf_a->quantizer->ntotal != ivf_b->quantizer->ntotal ||
            ivf_a->quantizer->ntotal != (faiss::idx_t)ivf_a->nlist) {
            return 0;
        }

        const uint8_t* codes_a = nullptr;
        const uint8_t* codes_b = nullptr;
        size_t code_size_a = 0;
        size_t code_size_b = 0;
        if (!coarse_quantizer_codes(ivf_a, &codes_a, &code_size_a) ||
            !coarse_quantizer_codes(ivf_b, &codes_b, &code_size_b)) {
            return 0;
        }
        if (code_size_a != code_size_b) {
            return 0;
        }
        const size_t nbytes = code_size_a * (size_t)ivf_a->nlist;
        if (nbytes == 0) {
            return 0;
        }
        if (codes_a == codes_b || memcmp(codes_a, codes_b, nbytes) == 0) {
            *out = 1;
        }
        return 0;
    }
    CATCH_AND_HANDLE
}

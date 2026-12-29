/* Portable C11 MPI shim for vlab (`--features mpi`).
 *
 * Isolates opaque MPI handles/macros (`MPI_COMM_WORLD`, `MPI_BYTE`, `MPI_ANY_SOURCE`,
 * `MPI_THREAD_FUNNELED`) whose C ABI differs across OpenMPI, MPICH, Intel MPI and Cray MPICH.
 */

#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const uint64_t VLAB_MPI_CHUNK = 16u * 1024u * 1024u;

static void write_mpi_err(int rc, const char *ctx, char *err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    char mpi_msg[MPI_MAX_ERROR_STRING];
    int len = 0;
    if (MPI_Error_string(rc, mpi_msg, &len) != MPI_SUCCESS || len <= 0) {
        snprintf(err_buf, err_cap, "%s (MPI error code %d)", ctx, rc);
        return;
    }
    if ((size_t)len >= sizeof(mpi_msg)) {
        len = (int)(sizeof(mpi_msg) - 1);
    }
    mpi_msg[len] = '\0';
    snprintf(err_buf, err_cap, "%s: %s", ctx, mpi_msg);
}

static void encode_u64_le(uint64_t v, uint8_t out[8]) {
    for (int i = 0; i < 8; ++i) {
        out[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    }
}

static uint64_t decode_u64_le(const uint8_t in[8]) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t)in[i]) << (8 * i);
    }
    return v;
}

int vlab_mpi_init(
    int *rank_out,
    int *size_out,
    int *provided_out,
    char *err_buf,
    size_t err_cap
) {
    int inited = 0;
    int rc = MPI_Initialized(&inited);
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Initialized", err_buf, err_cap);
        return rc;
    }
    int provided = MPI_THREAD_SINGLE;
    if (!inited) {
        rc = MPI_Init_thread(NULL, NULL, MPI_THREAD_FUNNELED, &provided);
        if (rc != MPI_SUCCESS) {
            write_mpi_err(rc, "MPI_Init_thread", err_buf, err_cap);
            return rc;
        }
    } else {
        rc = MPI_Query_thread(&provided);
        if (rc != MPI_SUCCESS) {
            provided = MPI_THREAD_SINGLE;
        }
    }
    /* Return errors to Rust instead of aborting the process. */
    (void)MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    int rank = 0;
    int size = 1;
    rc = MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Comm_rank", err_buf, err_cap);
        return rc;
    }
    rc = MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Comm_size", err_buf, err_cap);
        return rc;
    }
    if (rank_out) {
        *rank_out = rank;
    }
    if (size_out) {
        *size_out = size;
    }
    if (provided_out) {
        *provided_out = provided;
    }
    return 0;
}

int vlab_mpi_finalize(char *err_buf, size_t err_cap) {
    int inited = 0;
    int finalized = 0;
    (void)MPI_Initialized(&inited);
    (void)MPI_Finalized(&finalized);
    if (!inited || finalized) {
        return 0;
    }
    int rc = MPI_Finalize();
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Finalize", err_buf, err_cap);
        return rc;
    }
    return 0;
}

int vlab_mpi_barrier(char *err_buf, size_t err_cap) {
    int rc = MPI_Barrier(MPI_COMM_WORLD);
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Barrier", err_buf, err_cap);
        return rc;
    }
    return 0;
}

int vlab_mpi_bcast_u64(int root, uint64_t *val, char *err_buf, size_t err_cap) {
    uint8_t hdr[8];
    encode_u64_le(val ? *val : 0u, hdr);
    int rc = MPI_Bcast(hdr, 8, MPI_BYTE, root, MPI_COMM_WORLD);
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Bcast", err_buf, err_cap);
        return rc;
    }
    if (val) {
        *val = decode_u64_le(hdr);
    }
    return 0;
}

int vlab_mpi_send_bytes(
    int dest,
    int tag,
    const uint8_t *buf,
    uint64_t len,
    char *err_buf,
    size_t err_cap
) {
    uint8_t hdr[8];
    encode_u64_le(len, hdr);
    int rc = MPI_Send(hdr, 8, MPI_BYTE, dest, tag, MPI_COMM_WORLD);
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Send(header)", err_buf, err_cap);
        return rc;
    }
    uint64_t offset = 0;
    while (offset < len) {
        uint64_t rem = len - offset;
        int chunk = (int)(rem > VLAB_MPI_CHUNK ? VLAB_MPI_CHUNK : rem);
        rc = MPI_Send(buf + offset, chunk, MPI_BYTE, dest, tag + 1, MPI_COMM_WORLD);
        if (rc != MPI_SUCCESS) {
            write_mpi_err(rc, "MPI_Send(body)", err_buf, err_cap);
            return rc;
        }
        offset += (uint64_t)chunk;
    }
    return 0;
}

int vlab_mpi_recv_len(
    int src,
    int tag,
    int *actual_src_out,
    uint64_t *len_out,
    char *err_buf,
    size_t err_cap
) {
    uint8_t hdr[8];
    MPI_Status status;
    int mpi_src = (src < 0) ? MPI_ANY_SOURCE : src;
    int rc = MPI_Recv(hdr, 8, MPI_BYTE, mpi_src, tag, MPI_COMM_WORLD, &status);
    if (rc != MPI_SUCCESS) {
        write_mpi_err(rc, "MPI_Recv(header)", err_buf, err_cap);
        return rc;
    }
    if (actual_src_out) {
        *actual_src_out = status.MPI_SOURCE;
    }
    if (len_out) {
        *len_out = decode_u64_le(hdr);
    }
    return 0;
}

int vlab_mpi_recv_body(
    int src,
    int tag,
    uint8_t *buf,
    uint64_t len,
    char *err_buf,
    size_t err_cap
) {
    uint64_t offset = 0;
    while (offset < len) {
        uint64_t rem = len - offset;
        int chunk = (int)(rem > VLAB_MPI_CHUNK ? VLAB_MPI_CHUNK : rem);
        int rc = MPI_Recv(buf + offset, chunk, MPI_BYTE, src, tag + 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (rc != MPI_SUCCESS) {
            write_mpi_err(rc, "MPI_Recv(body)", err_buf, err_cap);
            return rc;
        }
        offset += (uint64_t)chunk;
    }
    return 0;
}

int vlab_mpi_library_version(char *buf, size_t cap) {
    if (!buf || cap == 0) {
        return -1;
    }
    char tmp[MPI_MAX_LIBRARY_VERSION_STRING];
    int len = 0;
    if (MPI_Get_library_version(tmp, &len) != MPI_SUCCESS || len <= 0) {
        buf[0] = '\0';
        return -1;
    }
    if ((size_t)len >= sizeof(tmp)) {
        len = (int)(sizeof(tmp) - 1);
    }
    tmp[len] = '\0';
    /* Keep the concise first line (e.g. "Open MPI v5.0.11, package: ..."). */
    char *nl = strchr(tmp, '\n');
    if (nl) {
        *nl = '\0';
    }
    snprintf(buf, cap, "%s", tmp);
    return 0;
}

int vlab_mpi_processor_name(char *buf, size_t cap) {
    if (!buf || cap == 0) {
        return -1;
    }
    char tmp[MPI_MAX_PROCESSOR_NAME];
    int len = 0;
    if (MPI_Get_processor_name(tmp, &len) != MPI_SUCCESS || len <= 0) {
        buf[0] = '\0';
        return -1;
    }
    if ((size_t)len >= sizeof(tmp)) {
        len = (int)(sizeof(tmp) - 1);
    }
    tmp[len] = '\0';
    snprintf(buf, cap, "%s", tmp);
    return 0;
}

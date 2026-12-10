#' Read JPEG's directly into torch tensors
#' @param path path to JPEG file
#'
#' @export
vision_read_jpeg <- function(path) {
  rcpp_vision_read_jpeg_float(path.expand(path))
}

.image_read_mode <- function(mode) {
  modes <- c(unchanged = 0L, gray = 1L, gray_alpha = 2L, rgb = 3L, rgb_alpha = 4L)
  m <- modes[mode]
  if (is.na(m)) stop("Unknown mode: ", mode,
                     ". Use one of: unchanged, gray, gray_alpha, rgb, rgb_alpha.")
  m
}

#' Read a PNG image into a float tensor
#'
#' Decodes a PNG file and returns a float32 CHW tensor with values in `[0, 1]`.
#'
#' @param path Path to the PNG file.
#' @param mode Read mode: one of `"unchanged"`, `"gray"`, `"gray_alpha"`,
#'   `"rgb"`, `"rgb_alpha"`. Default: `"unchanged"`.
#'
#' @returns `Tensor[C, H, W]` float32 with values in `[0, 1]`.
#'
#' @export
vision_read_png <- function(path, mode = "unchanged") {
  rcpp_vision_read_png(path.expand(path), .image_read_mode(mode))
}

#' Read an image file (JPEG or PNG) into a float tensor
#'
#' Auto-detects the image format and returns a float32 CHW tensor with
#' values in `[0, 1]`.
#'
#' @param path Path to the image file (JPEG or PNG).
#' @param mode Read mode: one of `"unchanged"`, `"gray"`, `"gray_alpha"`,
#'   `"rgb"`, `"rgb_alpha"`. Default: `"unchanged"`.
#'
#' @returns `Tensor[C, H, W]` float32 with values in `[0, 1]`.
#'
#' @export
vision_read_image <- function(path, mode = "unchanged") {
  rcpp_vision_read_image(path.expand(path), .image_read_mode(mode))
}

#' Encode a tensor as JPEG bytes
#'
#' Encodes a uint8 CHW tensor as a JPEG byte tensor. CPU-only.
#'
#' @param tensor `Tensor[C, H, W]` of dtype `uint8`.
#' @param quality JPEG quality (1–100). Default: 75L.
#'
#' @returns `Tensor[N]` of dtype `uint8` containing the JPEG bytes.
#'
#' @export
vision_encode_jpeg <- function(tensor, quality = 75L) {
  rcpp_vision_encode_jpeg(tensor, as.integer(quality))
}

#' Encode a tensor as PNG bytes
#'
#' Encodes a uint8 CHW tensor as a PNG byte tensor. CPU-only.
#'
#' @param tensor `Tensor[C, H, W]` of dtype `uint8`.
#' @param compression_level PNG compression level (0–9). Default: 6L.
#'
#' @returns `Tensor[N]` of dtype `uint8` containing the PNG bytes.
#'
#' @export
vision_encode_png <- function(tensor, compression_level = 6L) {
  rcpp_vision_encode_png(tensor, as.integer(compression_level))
}

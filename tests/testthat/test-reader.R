test_that("can read img", {
  img <- vision_read_jpeg(test_path("imgs/image_00001.jpg"))
  expect_tensor(img)
  expect_equal(img$dtype$.type(), "Float")
})

test_that("vision_read_png returns float CHW tensor", {
  skip_if_not(torchvisionlib_is_installed())
  img <- vision_read_png(test_path("imgs/image_00001.png"))
  expect_tensor_dtype(img, torch::torch_float())
  expect_equal(img$ndim, 3L)
  expect_true(all(as.numeric(img$max()) <= 1.0))
})

test_that("vision_read_png mode rgb forces 3 channels", {
  skip_if_not(torchvisionlib_is_installed())
  img <- vision_read_png(test_path("imgs/image_00001.png"), mode = "rgb")
  expect_equal(img$shape[1], 3L)
})

test_that("vision_read_image auto-detects JPEG", {
  skip_if_not(torchvisionlib_is_installed())
  img <- vision_read_image(test_path("imgs/image_00001.jpg"))
  expect_tensor_dtype(img, torch::torch_float())
})

test_that("vision_read_image auto-detects PNG", {
  skip_if_not(torchvisionlib_is_installed())
  img <- vision_read_image(test_path("imgs/image_00001.png"))
  expect_tensor_dtype(img, torch::torch_float())
})

test_that("vision_encode_jpeg returns 1D byte tensor", {
  skip_if_not(torchvisionlib_is_installed())
  img_uint8 <- (vision_read_jpeg(test_path("imgs/image_00001.jpg")) * 255)$to(
    dtype = torch::torch_uint8()
  )
  encoded <- vision_encode_jpeg(img_uint8, 90L)
  expect_tensor_dtype(encoded, torch::torch_uint8())
  expect_equal(encoded$ndim, 1L)
})

test_that("vision_encode_jpeg errors on float input", {
  skip_if_not(torchvisionlib_is_installed())
  img_float <- vision_read_jpeg(test_path("imgs/image_00001.jpg"))
  expect_error(vision_encode_jpeg(img_float, 90L))
})

test_that("vision_encode_png / vision_read_png round-trip", {
  skip_if_not(torchvisionlib_is_installed())
  original <- torch::torch_randint(0L, 256L, c(3L, 8L, 8L),
                                   dtype = torch::torch_uint8())
  encoded <- vision_encode_png(original, 6L)
  raw_bytes <- as.raw(as.integer(encoded$cpu()$numpy()))
  tmpfile <- tempfile(fileext = ".png")
  writeBin(raw_bytes, tmpfile)
  decoded <- vision_read_png(tmpfile)
  expect_tensor_shape(decoded, c(3L, 8L, 8L))
  expect_tensor_dtype(decoded, torch::torch_float())
})

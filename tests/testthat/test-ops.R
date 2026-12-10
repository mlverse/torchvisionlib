test_that("nms", {
  torch::torch_manual_seed(1)
  boxes <- create_tensors_with_iou(10, 1)
  scores <- torch::torch_rand(10)
  result <- ops_nms(boxes, scores, 1)
  reference <- torch::torch_tensor(as.integer(c(0, 2, 5, 7, 3, 9, 8, 1, 4, 6) + 1))
  expect_equal_to_tensor(result, reference)

  expect_error(
    ops_nms(torch::torch_rand(4), torch::torch_rand(3), 0.5),
    regexp = "boxes should be a 2d tensor, got 1D"
  )
  expect_error(
    ops_nms(torch::torch_rand(3, 5), torch::torch_rand(3), 0.5),
    regexp = "boxes should have 4 elements in dimension 1, got 5"
  )
  expect_error(
    ops_nms(torch::torch_rand(3, 4), torch::torch_rand(3,2), 0.5),
    regexp = "scores should be a 1d tensor, got 2D"
  )
  expect_error(
    ops_nms(torch::torch_rand(3, 4), torch::torch_rand(4), 0.5),
    regexp = "boxes and scores should have same number of elements in dimension 0, got 3 and 4"
  )

})

test_that("deform_conv", {

  input <- torch_rand(4, 3, 10, 10)
  kh <- kw <- 3
  weight <- torch_rand(5, 3, kh, kw)
  offset <- torch_rand(4, 2 * kh * kw, 8, 8)
  mask <- torch_rand(4, kh * kw, 8, 8)
  out <- ops_deform_conv2d(input, offset, weight, mask = mask)
  expect_equal(out$shape, c(4,5,8,8))

  expect_error(
    ops_deform_conv2d(torch_rand(10), offset, weight, mask = mask),
    regexp = "Expected input_c.ndimension()"
  )
  expect_error(
    ops_deform_conv2d(input, torch_rand(5, 4, kh, kw), weight, mask = mask),
    regexp = "the shape of the offset tensor at"
  )

})

test_that("ps roi align works", {

  torch::torch_manual_seed(2)
  input <- torch_randn(1, 3, 28, 28)
  boxes <- list(torch_tensor(matrix(c(1,1,5,5), ncol = 4)))

  roi <- nn_ps_roi_align(output_size = c(1, 1))

  output <- roi(input, boxes)
  expect_equal(
    as.numeric(output),
    # result validated with pytorch.
    c(0.105428881943226, -0.360159754753113, 0.21501287817955),
    tolerance = 1e-4
  )
})

test_that("ops_roi_align returns correct shape", {
  skip_if_not(torchvisionlib_is_installed())
  input <- torch::torch_rand(2, 3, 10, 10)
  rois <- torch::torch_tensor(matrix(c(1, 0, 0, 5, 5,
                                       2, 2, 2, 8, 8), nrow = 2, byrow = TRUE))
  out <- ops_roi_align(input, rois, output_size = c(3, 3))
  expect_tensor_shape(out, c(2L, 3L, 3L, 3L))
})

test_that("ops_roi_align handles List input", {
  skip_if_not(torchvisionlib_is_installed())
  input <- torch::torch_rand(2, 3, 10, 10)
  boxes <- list(
    torch::torch_tensor(matrix(c(0, 0, 5, 5), nrow = 1)),
    torch::torch_tensor(matrix(c(2, 2, 8, 8), nrow = 1))
  )
  out <- ops_roi_align(input, boxes, output_size = c(3, 3))
  expect_tensor_shape(out, c(2L, 3L, 3L, 3L))
})

test_that("ops_roi_align handles empty rois", {
  skip_if_not(torchvisionlib_is_installed())
  input <- torch::torch_rand(1, 3, 10, 10)
  rois <- torch::torch_zeros(0, 5)
  out <- ops_roi_align(input, rois, output_size = c(3, 3))
  expect_equal(out$shape[1], 0L)
})

test_that("ops_roi_pool returns correct shape", {
  skip_if_not(torchvisionlib_is_installed())
  input <- torch::torch_rand(2, 3, 10, 10)
  rois <- torch::torch_tensor(matrix(c(1, 0, 0, 5, 5,
                                       2, 2, 2, 8, 8), nrow = 2, byrow = TRUE))
  out <- ops_roi_pool(input, rois, output_size = c(3, 3))
  expect_tensor_shape(out, c(2L, 3L, 3L, 3L))
})

test_that("ops_roi_pool handles empty rois", {
  skip_if_not(torchvisionlib_is_installed())
  input <- torch::torch_rand(1, 3, 10, 10)
  rois <- torch::torch_zeros(0, 5)
  out <- ops_roi_pool(input, rois, output_size = c(3, 3))
  expect_equal(out$shape[1], 0L)
})

test_that("ops_ps_roi_pool returns correct shape", {
  skip_if_not(torchvisionlib_is_installed())
  # ps_roi_pool requires C = output_h * output_w * k_channels
  # use 1x1 output with 3 channels: C = 3
  input <- torch::torch_rand(2, 3, 10, 10)
  rois <- torch::torch_tensor(matrix(c(1, 0, 0, 5, 5,
                                       2, 2, 2, 8, 8), nrow = 2, byrow = TRUE))
  out <- ops_ps_roi_pool(input, rois, output_size = c(1, 1))
  expect_tensor_shape(out, c(2L, 3L, 1L, 1L))
})

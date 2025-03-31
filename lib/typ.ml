module Arr = Owl.Dense.Ndarray.S
module Mat = Owl.Dense.Matrix.S
module Linalg = Owl.Linalg.S

let base =
  Sofo.Optimizer.Config.Base.{ default with device = Torch.Device.cuda_if_available () }

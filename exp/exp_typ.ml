open Base
open Lib

module type T = sig
  module Rnn : Rnn.T
  module C : Task.Context_transitions
end

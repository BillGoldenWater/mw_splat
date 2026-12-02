local this = script.object

function OnStart()
	local splats = {
		background = { "%background%" },
		splats = {
			"%splats%",
		},
	}

	local bg = game.InstantiateClientUIControl("%controlId%", this)
	bg.sizeDeltaX = splats.background[5]
	bg.sizeDeltaY = splats.background[6]

	bg:SetImage(Enum.ImageSource.StaticReference, 100001)
	bg.imageColor = Color(splats.background[1], splats.background[2], splats.background[3], splats.background[4])
	bg.imageType = Enum.ImageType.Stretch
	bg.enableMask = false
	bg.fillType = Enum.ImageFillType.Unused

	for _, v in ipairs(splats.splats) do
		local img = game.InstantiateClientUIControl("%controlId%", this)

		img.anchoredPositionX = v[1]
		img.anchoredPositionY = v[2]
		img.sizeDeltaX = v[3]
		img.sizeDeltaY = v[4]
		img.localRotationZ = v[5]
		img.localScaleX = v[10]
		img.localScaleY = v[11]

		img:SetImage(Enum.ImageSource.StaticReference, 106057)
		img.imageColor = Color(v[6], v[7], v[8], v[9])
		img.imageType = Enum.ImageType.Stretch
		img.enableMask = false
		img.fillType = Enum.ImageFillType.Unused
	end
end

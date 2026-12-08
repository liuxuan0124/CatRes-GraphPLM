#!usr/bin/perl -w
############################################################################
#由输入的标准化后的@WOP计算@JSD数组并返回
############################################################################
package VJSD;
BEGIN{}

sub VJSD
{
	my(@WOP)=@_;
	
	my $chain_len=scalar(@WOP);
	my @residue_back=(0.078,0.051,0.041,0.052,0.024,0.034,0.059,0.083,0.025,0.062,0.092,0.056,0.024,0.044,0.043,0.059,0.055,0.014,0.034,0.072);
	my @over_back=(0.504,0.132,0.111,0.243,0.663,0.226,0.117,0.507,0.244,0.043);    ###background of ten overlapping sets based on blosum62 background
	my $i=0;
	my $j=0;
	my @JSD=();
	my @RVD=();
	my @VJSD=();
	
	for($i=0;$i<$chain_len;$i++)
	{
		for($j=0;$j<20;$j++)
		{
			if($WOP[$i][$j]>0)
			{
				$JSD[$i]+=$WOP[$i][$j]*log($WOP[$i][$j]/(0.5*$WOP[$i][$j]+0.5*$residue_back[$j]));
			}
			$JSD[$i]+=$residue_back[$j]*log($residue_back[$j]/(0.5*$WOP[$i][$j]+0.5*$residue_back[$j]));
		}
	}
	my $max=0;
	my $min=0;
	for($i=0;$i<$chain_len;$i++)                   
	{
		if($JSD[$i]>$max){$max=$JSD[$i];}
		if($JSD[$i]<$min){$min=$JSD[$i];}
	}
	for($i=0;$i<$chain_len;$i++)                         #####jsd_score is normolized
	{
		$JSD[$i]=$JSD[$i]/($max-$min);
	}
	
	################################################################
	
	my @sum_over=();
	for($i=0;$i<$chain_len;$i++)
	{
		@sum_over=();
		$sum_over[0]=$WOP[$i][2]+$WOP[$i][5]+$WOP[$i][15]+$WOP[$i][3]+$WOP[$i][6]+$WOP[$i][4]+$WOP[$i][16]+$WOP[$i][11]+$WOP[$i][1]+$WOP[$i][8]+$WOP[$i][18]+$WOP[$i][17];
		$sum_over[1]=$WOP[$i][11]+$WOP[$i][8]+$WOP[$i][1];
		$sum_over[2]=$WOP[$i][3]+$WOP[$i][6];
		$sum_over[3]=$WOP[$i][11]+$WOP[$i][8]+$WOP[$i][1]+$WOP[$i][3]+$WOP[$i][6];
		$sum_over[4]=$WOP[$i][0]+$WOP[$i][7]+$WOP[$i][4]+$WOP[$i][16]+$WOP[$i][9]+$WOP[$i][19]+$WOP[$i][10]+$WOP[$i][11]+$WOP[$i][8]+$WOP[$i][13]+$WOP[$i][18]+$WOP[$i][17]+$WOP[$i][12];
		$sum_over[5]=$WOP[$i][9]+$WOP[$i][19]+$WOP[$i][10];
		$sum_over[6]=$WOP[$i][13]+$WOP[$i][18]+$WOP[$i][17]+$WOP[$i][8];
		$sum_over[7]=$WOP[$i][14]+$WOP[$i][2]+$WOP[$i][3]+$WOP[$i][16]+$WOP[$i][4]+$WOP[$i][0]+$WOP[$i][7]+$WOP[$i][15]+$WOP[$i][19];
		$sum_over[8]=$WOP[$i][0]+$WOP[$i][15]+$WOP[$i][7]+$WOP[$i][4];
		$sum_over[9]=$WOP[$i][14];
		
		for($j=0;$j<10;$j++)
		{
			if($sum_over[$j]>0)
			{
				$RVD[$i]+=$sum_over[$j]*log($sum_over[$j]/$over_back[$j])
			}
			else
			{
				$RVD[$i]+=0;
			}
		}
	}
	
	$max=0;
	$min=0;
	for($i=0;$i<$chain_len;$i++)                   
	{
		if($RVD[$i]>$max){$max=$RVD[$i];}
		if($RVD[$i]<$min){$min=$RVD[$i];}
	}
	for($i=0;$i<$chain_len;$i++)                         #####RVD score is normolized
	{
		$RVD[$i]=$RVD[$i]/($max-$min);
	}
	################################################################
	
	for($i=0;$i<$chain_len;$i++)                        ####VJSD score
	{
		$VJSD[$i]=sqrt($RVD[$i]*$RVD[$i]+$JSD[$i]*$JSD[$i]);
	}
	
	
	
	return(@VJSD);
}
return 1;
END{}